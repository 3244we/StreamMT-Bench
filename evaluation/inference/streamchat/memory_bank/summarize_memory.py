# -*- coding: utf-8 -*-
import sys 
sys.path.append('../memory_bank')
# from azure_client import LLMClientSimple
import json
import os
try:
    import openai
except ImportError:
    # LLMClientLLaMA3 is fully local; only LLMClientSimple needs OpenAI.
    openai = None
import argparse
import copy
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class LLMClientSimple:

    def __init__(self,gen_config=None):
        if openai is None:
            raise RuntimeError(
                "LLMClientSimple requires the optional 'openai' package."
            )
        
        openai.api_key = os.getenv("OPENAI_API_KEY")
        
        self.disable_tqdm = False
        self.gen_config = gen_config 

    def generate_text_simple(self,prompt,prompt_num,language='en'):
        self.gen_config['n'] = prompt_num
        retry_times,count = 5,0
        response = None
        while response is None and count<retry_times:
            try:
                request = copy.deepcopy(self.gen_config)
                # print(prompt)
                if language=='cn':
                    message = [
                    # "The following is a conversation record between a human and a smart AI assistant who understands psychology."
                    {"role": "system", "content": "\u4ee5\u4e0b\u662f\u4e00\u4e2a\u4eba\u7c7b\u548c\u4e00\u4e2a\u806a\u660e\u3001\u61c2\u5fc3\u7406\u5b66\u7684AI\u52a9\u624b\u4e4b\u95f4\u7684\u5bf9\u8bdd\u8bb0\u5f55\u3002"},
                    # "Hello! Please help me summarize the conversation."
                    {"role": "user", "content": "\u4f60\u597d\uff01\u8bf7\u5e2e\u6211\u5bf9\u5bf9\u8bdd\u5185\u5bb9\u5f52\u7eb3\u603b\u7ed3"},
                    # "OK, I will do my best to help you."
                    {"role": "system", "content": "\u597d\u7684\uff0c\u6211\u4f1a\u5c3d\u529b\u5e2e\u4f60\u7684\u3002"},
                    {"role": "user", "content": f"{prompt}"}]
                else:
                    message = [
                    {"role": "system", "content": "Below is a transcript of a conversation between a human and an AI assistant that is intelligent and knowledgeable in psychology."},
                    {"role": "user", "content": "Hello! Please help me summarize the content of the conversation."},
                    {"role": "system", "content": "Sure, I will do my best to assist you."},
                    {"role": "user", "content": f"{prompt}"}]
                response = openai.ChatCompletion.create(
                    **request, messages=message)
                # print(prompt)
            except Exception as e:
                print(e)
                if 'This model\'s maximum context' in str(e):
                        cut_length = 1800-200*(count)
                        print('max context length reached, cut to {}'.format(cut_length))
                        prompt = prompt[-cut_length:]
                        response=None
                count+=1
        if response:
            task_desc = response['choices'][0]['message']['content'] #[response['choices'][i]['text'] for i in range(len(response['choices']))]
        else:
            task_desc = ''
        return task_desc
    

chatgpt_config = {"model": "gpt-3.5-turbo",
        "temperature": 0.7,
        "max_tokens": 400,
        "top_p": 1.0,
        "frequency_penalty": 0.4,
        "presence_penalty": 0.2, 
        # stop sequence "\u00acHuman\u00ac"
        "stop": ["<|im_end|>", "\u00ac\u4eba\u7c7b\u00ac"]
        }

# llm_client = LLMClientSimple(chatgpt_config)
class LLMClientLLaMA3:

    def __init__(self, gen_config=None, model_name='local-llama3'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(self.device)
        self.gen_config = gen_config

    def generate_text_simple(self, prompt, prompt_num, language='en'):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            inputs.input_ids,
            max_length=self.gen_config['max_tokens'],
            num_return_sequences=prompt_num,
            temperature=self.gen_config['temperature'],
            top_p=self.gen_config['top_p'],
            # repetition_penalty=self.gen_config['frequency_penalty']
        )
        task_desc = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return task_desc
    

def summarize_memory(memory_dir, llm_client, name=None,language='cn'):
    boot_name = 'AI'
    gen_prompt_num = 1
    memory = json.loads(open(memory_dir,'r',encoding='utf8').read())
    all_prompts,all_his_prompts, all_person_prompts = [],[],[]
    for k,v in memory.items():
        if name != None and k != name:
            continue
        user_name = k
        print(f'Updating memory for user {user_name}')
        if v.get('history') == None:
            continue
        history = v['history']
        if v.get('summary') == None:
            memory[user_name]['summary'] = {}
        if v.get('personality') == None:
            memory[user_name]['personality'] = {}
        for date, content in history.items():
            # print(f'Updating memory for date {date}')
            his_flag = False if (date in v['summary'].keys() and v['summary'][date]) else True
            person_flag = False if (date in v['personality'].keys() and v['personality'][date]) else True
            hisprompt = summarize_content_prompt(content,user_name,boot_name,language)
            person_prompt = summarize_person_prompt(content,user_name,boot_name,language)
            if his_flag:
                his_summary = llm_client.generate_text_simple(prompt=hisprompt,prompt_num=gen_prompt_num,language=language)
                memory[user_name]['summary'][date] = {'content':his_summary}
            if person_flag:
                person_summary = llm_client.generate_text_simple(prompt=person_prompt,prompt_num=gen_prompt_num,language=language)
                memory[user_name]['personality'][date] = person_summary
        
        overall_his_prompt = summarize_overall_prompt(list(memory[user_name]['summary'].items()),language=language)
        overall_person_prompt = summarize_overall_personality(list(memory[user_name]['personality'].items()),language=language)
        memory[user_name]['overall_history'] = llm_client.generate_text_simple(prompt=overall_his_prompt,prompt_num=gen_prompt_num,language=language)
        memory[user_name]['overall_personality'] = llm_client.generate_text_simple(prompt=overall_person_prompt,prompt_num=gen_prompt_num,language=language)
    
    
    with open(memory_dir,'w',encoding='utf8') as f:
        print(f'Sucessfully update memory for {name}')
        json.dump(memory,f,ensure_ascii=False)
    
    # print(memory)
    # assert 1==2
    return memory

def summarize_content_prompt(content,user_name,boot_name,language='en'):
    # Chinese prompt (language == "cn"): "Please summarize the following dialogue as concisely as possible, extracting its topics and key information. If there are several key events, summarize them point by point. Dialogue content:\n"
    prompt = '\u8bf7\u603b\u7ed3\u4ee5\u4e0b\u7684\u5bf9\u8bdd\u5185\u5bb9\uff0c\u5c3d\u53ef\u80fd\u7cbe\u70bc\uff0c\u63d0\u53d6\u5bf9\u8bdd\u7684\u4e3b\u9898\u548c\u5173\u952e\u4fe1\u606f\u3002\u5982\u679c\u6709\u591a\u4e2a\u5173\u952e\u4e8b\u4ef6\uff0c\u53ef\u4ee5\u5206\u70b9\u603b\u7ed3\u3002\u5bf9\u8bdd\u5185\u5bb9\uff1a\n' if language=='cn' else 'Please summarize the following dialogue as concisely as possible, extracting the main themes and key information. If there are multiple key events, you may summarize them separately. Dialogue content:\n'
    for dialog in content:
        query = dialog['query']
        response = dialog['response']
        # prompt += f"\nUser: {query.strip()}"
        # prompt += f"\nAI: {response.strip()}"
        # "{user_name}: {query}" (full-width colon separator)
        prompt += f"\n{user_name}\uff1a{query.strip()}"
        # "{boot_name}: {response}" (full-width colon separator)
        prompt += f"\n{boot_name}\uff1a{response.strip()}"
    # Chinese: "\nSummary:"; English: "\nSummarization:" (both with a full-width colon)
    prompt += ('\n\u603b\u7ed3\uff1a' if language=='cn' else '\nSummarization\uff1a')
    return prompt

def summarize_overall_prompt(content,language='en'):
    # Chinese prompt (language == "cn"): "Please summarize the following events at a high level, as concisely as possible, keeping the core key information. Events:\n"
    prompt = '\u8bf7\u9ad8\u5ea6\u6982\u62ec\u4ee5\u4e0b\u7684\u4e8b\u4ef6\uff0c\u5c3d\u53ef\u80fd\u7cbe\u70bc\uff0c\u6982\u62ec\u5e76\u4fdd\u7559\u5176\u4e2d\u6838\u5fc3\u7684\u5173\u952e\u4fe1\u606f\u3002\u6982\u62ec\u4e8b\u4ef6\uff1a\n' if language=='cn' else "Please provide a highly concise summary of the following event, capturing the essential key information as succinctly as possible. Summarize the event:\n"
    for date,summary_dict in content:
        summary = summary_dict['content']
        # Chinese: "\nThe events that happened at {date} were {summary}"
        prompt += (f"\n\u65f6\u95f4{date}\u53d1\u751f\u7684\u4e8b\u4ef6\u4e3a{summary.strip()}" if language=='cn' else f"At {date}, the events are {summary.strip()}")
    # Chinese: "\nSummary:"; English: "\nSummarization:" (both with a full-width colon)
    prompt += ('\n\u603b\u7ed3\uff1a' if language=='cn' else '\nSummarization\uff1a')
    return prompt

def summarize_overall_personality(content,language='en'):
    # Chinese prompt (language == "cn"): "Below are the personality traits and moods the user showed across multiple dialogues, and the currently suitable response strategies:\n"
    prompt = '\u4ee5\u4e0b\u662f\u7528\u6237\u5728\u591a\u6bb5\u5bf9\u8bdd\u4e2d\u5c55\u73b0\u51fa\u6765\u7684\u4eba\u683c\u7279\u8d28\u548c\u5fc3\u60c5\uff0c\u4ee5\u53ca\u5f53\u4e0b\u5408\u9002\u7684\u56de\u590d\u7b56\u7565\uff1a\n' if language=='cn' else "The following are the user's exhibited personality traits and emotions throughout multiple dialogues, along with appropriate response strategies for the current situation:"
    for date,summary in content:
        # Chinese: "\nThe analysis at {date} is {summary}"
        prompt += (f"\n\u5728\u65f6\u95f4{date}\u7684\u5206\u6790\u4e3a{summary.strip()}" if language=='cn' else f"At {date}, the analysis shows {summary.strip()}")
    # Chinese: "\nPlease summarize overall the user's personality and the most suitable response strategy for the AI lover, as concisely as possible. Summary:"
    prompt += ('\n\u8bf7\u603b\u4f53\u6982\u62ec\u7528\u6237\u7684\u6027\u683c\u548cAI\u604b\u4eba\u6700\u5408\u9002\u7684\u56de\u590d\u7b56\u7565\uff0c\u5c3d\u91cf\u7b80\u6d01\u7cbe\u70bc\uff0c\u9ad8\u5ea6\u6982\u62ec\u3002\u603b\u7ed3\u4e3a\uff1a' if language=='cn' else "Please provide a highly concise and general summary of the user's personality and the most appropriate response strategy for the AI lover, summarized as:")
    return prompt

def summarize_person_prompt(content,user_name,boot_name,language):
    # Chinese prompt (language == "cn"): "Based on the following dialogue, infer and summarize {user_name}'s personality traits and mood, and devise a response strategy from your inference. Dialogue content:\n"
    prompt = f'\u8bf7\u6839\u636e\u4ee5\u4e0b\u7684\u5bf9\u8bdd\u63a8\u6d4b\u603b\u7ed3{user_name}\u7684\u6027\u683c\u7279\u70b9\u548c\u5fc3\u60c5\uff0c\u5e76\u6839\u636e\u4f60\u7684\u63a8\u6d4b\u5236\u5b9a\u56de\u590d\u7b56\u7565\u3002\u5bf9\u8bdd\u5185\u5bb9\uff1a\n' if language=='cn' else f"Based on the following dialogue, please summarize {user_name}'s personality traits and emotions, and devise response strategies based on your speculation. Dialogue content:\n"
    for dialog in content:
        query = dialog['query']
        response = dialog['response']
        # prompt += f"\nUser: {query.strip()}"
        # prompt += f"\nAI: {response.strip()}"
        # "{user_name}: {query}" (full-width colon separator)
        prompt += f"\n{user_name}\uff1a{query.strip()}"
        # "{boot_name}: {response}" (full-width colon separator)
        prompt += f"\n{boot_name}\uff1a{response.strip()}"

    # Chinese: "\n{user_name}'s personality traits, mood, and {boot_name}'s response strategy are:"
    prompt += (f'\n{user_name}\u7684\u6027\u683c\u7279\u70b9\u3001\u5fc3\u60c5\u3001{boot_name}\u7684\u56de\u590d\u7b56\u7565\u4e3a\uff1a' if language=='cn' else f"\n{user_name}'s personality traits, emotions, and {boot_name}'s response strategy are:")
    return prompt


if __name__ == '__main__':
    summarize_memory('../memories/eng_memory_cases.json',language='en')


                

