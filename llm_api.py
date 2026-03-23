import json
import torch
import transformers
import httpx

from openai import OpenAI
from transformers import Qwen3VLForConditionalGeneration
from transformers import pipeline, AutoModelForCausalLM, AutoProcessor, AutoTokenizer, AutoConfig, GenerationConfig

class Qwen3VLApi:
    def __init__(self, work_dir, model_id, temperature=1.0, top_p=0.9, max_new_tokens=10000, device_map="auto"):
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        model_path = f"{work_dir}/models/{model_id}"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=device_map
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

    def request(self, user_prompt):
        # print(f"Model prompt: {user_prompt}")
        messages = [
            {
                "role": "user", 
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt
                    },
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)
        generated_ids = self.model.generate(**inputs, temperature=self.temperature, top_p=self.top_p, max_new_tokens=self.max_new_tokens)
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        # print(f"Model output: {output_text}")
        return output_text

    def request_image(self, user_prompt, base_encoded_image):
        # print(f"Model prompt: {user_prompt}")
        messages = [
            {
                "role": "user", 
                "content": [
                    {
                        "type": "image",
                        "image": base_encoded_image,
                    },
                    {
                        "type": "text",
                        "text": user_prompt
                    },
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)
        generated_ids = self.model.generate(**inputs, temperature=self.temperature, top_p=self.top_p, max_new_tokens=self.max_new_tokens)
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        # print(f"Model output: {output_text}")
        return output_text

    def request_image_image(self, user_prompt, base_encoded_image_1, base_encoded_image_2):
        # print(f"Model prompt: {user_prompt}")
        messages = [
            {
                "role": "user", 
                "content": [
                    {
                        "type": "image",
                        "image": base_encoded_image_1,
                    },
                    {
                        "type": "image",
                        "image": base_encoded_image_2,
                    },
                    {
                        "type": "text",
                        "text": user_prompt
                    },
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)
        generated_ids = self.model.generate(**inputs, temperature=self.temperature, top_p=self.top_p, max_new_tokens=self.max_new_tokens)
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        # print(f"Model output: {output_text}")
        return output_text

    def request_code_code(self, user_prompt, code_1, code_2):
        # print(f"Model prompt: {user_prompt}")
        messages = [
            {
                "role": "user", 
                "content": [
                    {
                        "type": "text",
                        "text": code_1
                    },
                    {
                        "type": "text",
                        "text": code_2
                    },
                    {
                        "type": "text",
                        "text": user_prompt
                    },
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)
        generated_ids = self.model.generate(**inputs, temperature=self.temperature, top_p=self.top_p, max_new_tokens=self.max_new_tokens)
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        # print(f"Model output: {output_text}")
        return output_text

    def request_image_code_image_code(self, user_prompt, base_encoded_image_1, code_1, base_encoded_image_2, code_2):
        # print(f"Model prompt: {user_prompt}")
        messages = [
            {
                "role": "user", 
                "content": [
                    {
                        "type": "image",
                        "image": base_encoded_image_1,
                    },
                    {
                        "type": "text",
                        "text": code_1
                    },
                    {
                        "type": "image",
                        "image": base_encoded_image_2,
                    },
                    {
                        "type": "text",
                        "text": code_2
                    },
                    {
                        "type": "text",
                        "text": user_prompt
                    },
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)
        generated_ids = self.model.generate(**inputs, temperature=self.temperature, top_p=self.top_p, max_new_tokens=self.max_new_tokens)
        generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        # print(f"Model output: {output_text}")
        return output_text


# class Qwen3_5VLApi:
#     def __init__(self, work_dir, model_id, temperature=1.0, top_p=0.9, max_new_tokens=10000, device_map="auto"):
#         self.temperature = temperature
#         self.top_p = top_p
#         self.max_new_tokens = max_new_tokens
#         self.model_path = f"{work_dir}/models/{model_id}"
#         self.client = OpenAI()

#     def request(self, user_prompt):
#         # print(f"Model prompt: {user_prompt}")
#         messages = [
#             {
#                 "role": "user", 
#                 "content": [
#                     {
#                         "type": "text",
#                         "text": user_prompt
#                     },
#                 ],
#             }
#         ]
#         chat_response = self.client.chat.completions.create(
#             model=self.model_path,
#             messages=messages,
#             max_tokens=self.max_new_tokens,
#             temperature=self.temperature,
#             top_p=self.top_p,
#             extra_body={
#                 "chat_template_kwargs": {"enable_thinking": False},
#             }, 
#         )
#         output_text = completion.choices[0].message.content
#         # print(f"Model output: {output_text}")
#         return output_text

class Qwen3_5VLApi:
    def __init__(self, work_dir, model_id, base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", temperature=1.0, top_p=0.95, max_new_tokens=2048, top_k=20):
        self.model_path = f"{work_dir}/models/{model_id}"
        self.model_id = f"Qwen/{model_id}"
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.top_k = top_k

        # ignore cluster proxy env vars
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            http_client=httpx.Client(trust_env=False),
        )

    def request(self, user_prompt):
        chat_response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": user_prompt}],
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            extra_body={"top_k": self.top_k},
        )
        return chat_response.choices[0].message.content