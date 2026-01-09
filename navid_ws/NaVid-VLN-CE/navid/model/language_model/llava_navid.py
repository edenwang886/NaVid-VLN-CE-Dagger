#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from typing import List, Optional, Tuple, Union
import os

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

from transformers import AutoConfig, AutoModelForCausalLM, \
                         LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast

from navid.model.navid_arch import NaVidMetaModel, NaVidMetaForCausalLM
from navid.constants import NAVIGATION_IDENTIFIER

class LlavaConfig(LlamaConfig):
    model_type = "llava"

class LlavaAttLlamaModel(NaVidMetaModel, LlamaModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaAttLlamaModel, self).__init__(config)

class LlavaLlamaAttForCausalLM(LlamaForCausalLM, NaVidMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaAttLlamaModel(config)

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

        # ---- LLM input capture configuration ----
        # 默认最多保存前 100 个 batch 的输入；
        # 可通过环境变量 NAVID_LLM_INPUT_MAX_BATCHES / NAVID_LLM_INPUT_SAVE_DIR 调整。
        env_max_batches = os.environ.get("NAVID_LLM_INPUT_MAX_BATCHES")
        if env_max_batches is not None:
            try:
                max_batches = int(env_max_batches)
            except ValueError:
                max_batches = 0
        else:
            max_batches = 100

        self._llm_input_max_batches = max_batches if max_batches is not None else 0
        self._llm_input_saved = 0

        default_dir = os.path.join(os.getcwd(), "navid_llm_inputs")
        self._llm_input_save_dir = os.environ.get("NAVID_LLM_INPUT_SAVE_DIR", default_dir)

        if self._llm_input_max_batches > 0 and self._llm_input_save_dir is not None:
            os.makedirs(self._llm_input_save_dir, exist_ok=True)



    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        prompts: Optional[List[str]] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if not self.training:
            if images[0].device != self.device:
                images[0] = images[0].to(device=self.device)
            if input_ids.device != self.device:
                input_ids = input_ids.to(device=self.device)

        input_ids, attention_mask, past_key_values, inputs_embeds, labels = self.prepare_inputs_labels_for_multimodal(input_ids, attention_mask, past_key_values, labels, images, prompts=prompts)

        # 在送入 LLaMA 之前，保存一份“成品 token”（text+vision 融合后的输入）
        self._maybe_save_llm_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            labels=labels,
            prompts=prompts,
        )

        torch.cuda.empty_cache()

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model/pipeline parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def _maybe_save_llm_inputs(
        self,
        input_ids: Optional[torch.LongTensor],
        attention_mask: Optional[torch.Tensor],
        inputs_embeds: Optional[torch.FloatTensor],
        labels: Optional[torch.LongTensor],
        prompts: Optional[List[str]],
    ) -> None:
        """
        保存“已经完成多模态融合、即将送入大语言模型”的输入。

        保存内容包括（视实际是否为 None 而定）：
        - input_ids
        - attention_mask
        - inputs_embeds（包含视觉+文本信息的最终 token embedding）
        - labels
        - prompts（原始文本提示）
        """
        if getattr(self, "_llm_input_max_batches", 0) <= 0:
            return
        if self._llm_input_saved >= self._llm_input_max_batches:
            return

        try:
            rank = os.environ.get("RANK", "0")
            index = self._llm_input_saved
            filename = f"batch_{index:06d}_rank{rank}.pt"
            save_path = os.path.join(self._llm_input_save_dir, filename)

            payload = {
                "input_ids": input_ids.detach().cpu() if input_ids is not None else None,
                "attention_mask": attention_mask.detach().cpu() if attention_mask is not None else None,
                "inputs_embeds": inputs_embeds.detach().cpu() if inputs_embeds is not None else None,
                "labels": labels.detach().cpu() if labels is not None else None,
                "prompts": prompts,
                "training": self.training,
            }

            torch.save(payload, save_path)
            print(f"[LlavaLlamaAttForCausalLM] Saved LLM inputs for batch {index} at: {save_path}")
            self._llm_input_saved += 1
        except Exception:
            # 任何保存过程中的异常都不影响正常训练 / 推理
            pass

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values:
            input_ids = input_ids[:, -1:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
                "images": kwargs.get("images", None),
            }
        )
        return model_inputs

AutoConfig.register("llava", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaAttForCausalLM)

"""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )


input_ids (输入ID)

做什么的？：这是最基本的输入。它是一个包含文本**词元ID（Token IDs）**的张量（Tensor）。简单来说，就是你输入的句子（比如 "天空是蓝色的"）被分词器（Tokenizer）转换成的一串数字（比如 [1, 513, 338, 11438, 2]）。

在此脚本中的特殊性：在这个多模态模型中，prepare_inputs_labels_for_multimodal 函数很可能会优先使用下面的 inputs_embeds。它会把 input_ids 和 images 合并处理成 inputs_embeds，然后可能把 input_ids 设为 None，因为模型不能同时接受 input_ids 和 inputs_embeds。

attention_mask (注意力掩码)

做什么的？：这是一个由 0 和 1 组成的张量，尺寸与 input_ids 相同。它告诉模型应该“注意”哪些词元，忽略哪些词元。

为什么需要？：当批量处理（batching）多个不同长度的句子时，短句子会用特殊的**[PAD]**词元填充以匹配最长句子的长度。attention_mask 会在[PAD]词元的位置上标记为 0，在真实词元的位置上标记为 1，这样自注意力（Self-Attention）机制就会忽略这些填充内容。

past_key_values (过去的键值)

做什么的？：这是一个缓存（cache）。在 Transformer 的自注意力机制中，每个词元都会生成一个“查询（Query）”、“键（Key）”和“值（Value）”。这个参数存储了所有已经处理过的词元的“键”和“值”。

为什么需要？：这是为了加速文本生成（推理）。当模型一个一个地生成新词时，如果没有这个缓存，它每生成一个新词都必须重新计算前面所有词的“键”和“值”。有了 past_key_values，模型只需要计算最新这一个词的“键”和“值”，然后把它们添加到缓存中，大大提高了生成速度。

inputs_embeds (输入嵌入)

做什么的？：这是 input_ids 的替代品。它允许你跳过模型的词嵌入层（embedding layer），直接传入一个代表输入的词嵌入向量张量。

在此脚本中的重要性：这是多模态融合的核心！prepare_inputs_labels_for_multimodal 函数 会：

获取图像 images 并通过视觉编码器（如 CLIP）将其转换为图像特征（或图像嵌入）。

获取文本 input_ids 并将其转换为文本嵌入。

将这些图像嵌入和文本嵌入**拼接（concatenate）**在一起，创建一个单一的 inputs_embeds 张量。 这就是 LLaVA 和 NaVid 架构“注入”视觉信息给 LLM 的方式。

use_cache (使用缓存)

做什么的？：一个布尔值（True 或 False）。如果为 True，模型会在其输出中返回 past_key_values（上面第3点提到的缓存），以便在下一个生成步骤中重复使用。

何时使用？：在推理/生成时设为 True，在训练时设为 False。

output_attentions (输出注意力)

做什么的？：一个布尔值。如果为 True，模型将输出所有 Transformer 层中自注意力模块计算出的注意力权重。

为什么需要？：主要用于研究和调试，可以帮助你“可视化”模型在处理信息时“关注”了哪些词元。

output_hidden_states (输出隐藏状态)

做什么的？：一个布尔值。如果为 True，模型将输出每一层 Transformer Block 计算后的隐藏状态（即特征向量）。

为什么需要？：默认情况下，模型只输出最后一层的隐藏状态。这个选项允许你访问中间层的特征，这在一些高级研究（如特征提取、模型分析）中很有用。

return_dict (返回字典)

做什么的？：一个布尔值。

如果为 True，模型会返回一个字典（或类似对象），你可以通过键名（key）来访问输出，比如 outputs.logits 或 outputs.past_key_values。这更易读。

如果为 False，模型会返回一个元组（tuple），你必须通过索引（index）来访问输出，比如 outputs[0]、outputs[1]。
"""
