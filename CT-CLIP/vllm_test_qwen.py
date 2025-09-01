import ray
import pandas as pd
import json
import os
import time

from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM, AutoTokenizer


def vllm_apply(config_path, prompt_list):
    with open(config_path, 'r') as f:
        configs = json.load(f)
    model_path = configs['model_path']
    sampling_params = SamplingParams(
        max_tokens=configs['max_tokens'],
        temperature=configs['temperature'],
        repetition_penalty=configs['repetition_penalty'],
        stop=["<|im_en|>", "<|endoftext|>"])
    llm = LLM(
        model=model_path,
        quantization=configs['quantization'],
        tensor_parallel_size=configs['tensor_parallel_size'],
        gpu_memory_utilization=configs['gpu_memory_utilization'],
        max_num_seqs=configs['max_num_seqs'],
        trust_remote_code=True,
        max_model_len=4096)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    prompt_token_list = []
    for prompt in prompt_list:
        messages = [
            {'role': 'system', 'content': 'You are a helpful assistant'},
            {'role': 'user', 'content': prompt}
        ]
        token = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        prompt_token_list.append(token)

    outputs = llm.generate(prompt_token_list, sampling_params=sampling_params)
    post_outputs = []
    for output in outputs:
        try:
            cur = output.outputs[0].text.split('<|im_end|>')[0]
        except:
            cur = 'error'
        post_outputs.append(cur)
    return post_outputs


def main():
    config_path = ''
    report_csv = ''
    out_csv = ''

    df = pd.read_csv(report_csv)
    reports = ['影像所见: {}\n诊断结论: {}'.format(df.loc[i, 'description'], df.loc[i, 'conclusion'])
               for i in range(df.shape[0])]
    prompt_template = '请将下述中文影像诊断报告翻译为英文:\n{}'
    prompts = [prompt_template.format(report) for report in reports]
    outputs = vllm_apply(config_path, prompts)
    df['eng_report'] = outputs
    df.to_csv(out_csv, index=False)


if __name__ == '__main__':
    main()
