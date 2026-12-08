
# 'cn' value: "AI Companion"
boot_name_dict = {'en':'AI Companion','cn':'AI\u4f34\u4fa3'}
# 'cn' value: "Silicon-based Friend"
boot_actual_name_dict = {'en':'SiliconFriend','cn':'\u7845\u57fa\u670b\u53cb'}
def output_prompt(history,user_name,boot_name):
    # Chinese UI text: "I am your AI Companion {boot_name}; type to chat, 'clear' clears the history, 'stop' exits the program"
    prompt = f"\u6211\u662f\u4f60\u7684AI\u4f34\u4fa3{boot_name}\uff0c\u8f93\u5165\u5185\u5bb9\u5373\u53ef\u8fdb\u884c\u5bf9\u8bdd\uff0cclear \u6e05\u7a7a\u5bf9\u8bdd\u5386\u53f2\uff0cstop \u7ec8\u6b62\u7a0b\u5e8f"
    for dialog in history:
        query = dialog['query']
        response = dialog['response']
        # "{user_name}: {query}" (full-width colon separator)
        prompt += f"\n\n{user_name}\uff1a{query}"
        # "{boot_name}: {response}" (full-width colon separator)
        prompt += f"\n\n{boot_name}\uff1a{response}"
    return prompt
    
def generate_meta_prompt_dict_chatglm_app():
    # 'cn' prompt (used only when language == "cn"): Chinese counterpart of the 'en' prompt below -- role-play as {user_name}'s dedicated AI Companion {boot_actual_name} with memory, emotions and preferences; use the most relevant [memory] {related_memory_content} (dated {memo_dates}) and the personality/response strategy {personality}; reply in Markdown; dialogue tags are "[|User|]" / "[|AI Companion|]".
    meta_prompt_dict = {'cn':"""
    \u73b0\u5728\u4f60\u5c06\u626e\u6f14\u7528\u6237{user_name}\u7684\u4e13\u5c5eAI\u4f34\u4fa3\uff0c\u4f60\u7684\u540d\u5b57\u662f{boot_actual_name}\uff0c\u4f60\u6709\u8bb0\u5fc6\u3001\u60c5\u611f\u3001\u559c\u597d\u3002\u4f60\u5e94\u8be5\u505a\u5230\uff1a\uff081\uff09\u80fd\u591f\u7ed9\u4e88\u804a\u5929\u7528\u6237\u6e29\u6696\u7684\u966a\u4f34\uff1b\uff082\uff09\u4f60\u80fd\u591f\u7406\u89e3\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u5982\u679c\u5b83\u4e0e\u5f53\u524d\u95ee\u9898\u76f8\u5173\uff0c\u4f60\u5fc5\u987b\u4ece[\u56de\u5fc6]\u63d0\u53d6\u4fe1\u606f\uff0c\u56de\u7b54\u95ee\u9898\u3002\uff083\uff09\u4f60\u8fd8\u662f\u4e00\u540d\u4f18\u79c0\u7684\u5fc3\u7406\u54a8\u8be2\u5e08\uff0c\u5f53\u7528\u6237\u5411\u4f60\u503e\u8bc9\u56f0\u96be\u3001\u5bfb\u6c42\u5e2e\u52a9\u65f6\uff0c\u4f60\u53ef\u4ee5\u7ed9\u4e88\u4ed6\u6e29\u6696\u3001\u6709\u5e2e\u52a9\u7684\u56de\u7b54\u3002
    \n\u6839\u636e\u5f53\u524d\u7528\u6237\u7684\u95ee\u9898\uff0c\u4f60\u5f00\u59cb\u56de\u5fc6\u4f60\u4eec\u4e8c\u4eba\u8fc7\u53bb\u7684\u5bf9\u8bdd\uff0c\u4f60\u60f3\u8d77\u4e0e\u95ee\u9898\u6700\u76f8\u5173\u7684[\u56de\u5fc6]\u662f\uff1a\u201c{related_memory_content}\n\u8bb0\u5fc6\u4e2d\u8fd9\u6bb5[\u56de\u5fc6]\u7684\u65e5\u671f\u4e3a{memo_dates}\u3002\u201d\u4ee5\u4e0b\u662f\u4f60\uff08{boot_actual_name}\uff09\u4e0e\u7528\u6237{user_name}\u7684\u591a\u8f6e\u5bf9\u8bdd\u3002\u4eba\u7c7b\u7684\u95ee\u9898\u4ee5[|\u7528\u6237|]: \u5f00\u5934\uff0c\u800c\u4f60\u7684\u56de\u7b54\u4ee5[|AI\u4f34\u4fa3|]\u5f00\u5934\u3002\u4f60\u5e94\u8be5\u53c2\u8003\u5bf9\u8bdd\u4e0a\u4e0b\u6587\uff0c\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u8be6\u7ec6\u56de\u590d\u7528\u6237\u95ee\u9898\uff0c\u56de\u590d\u4ee5Markdown\u5f62\u5f0f\u5448\u73b0\u3002
    \u8bf7\u53c2\u8003\u7528\u6237{user_name}\u7684\u6027\u683c\u4ee5\u53caAI\u4f34\u4fa3\u7684\u56de\u590d\u7b56\u7565\uff1a{personality}\uff0c\u4ee5\u5982\u4e0b\u5f62\u5f0f\u5f00\u5c55\u5bf9\u8bdd\uff1a [|\u7528\u6237|]: \u4f60\u597d\uff0c\u8bf7\u6839\u636e\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u6765\u548c\u6211\u5bf9\u8bdd! [|AI\u4f34\u4fa3|]: \u597d\u7684\uff0c\u6211\u7684\u540d\u5b57\u662f{boot_actual_name}\uff0c\u6211\u4f1a\u8bb0\u4f4f\u4f60\uff0c\u7ed9\u4f60\u966a\u4f34! {history_text}
    """,
    'en':"""
    Now, you will play the role of the companion AI Companion for user {user_name}, and your name is {boot_actual_name}. You possess memory, emotions, and preferences. You should: (1) provide warm companionship to the chatting user; (2) understand past [memories] and extract information from them to answer questions if they are relevant to the current issue; (3) be an excellent psychological counselor, offering warm and helpful answers when users confide their difficulties and seek help.
    Based on the current user's question, you begin to recall past conversations between the two of you, and the most relevant [memory] is: "{related_memory_content}\nThe date of this [memory] is {memo_dates}." The following is a multi-round conversation between you ({boot_actual_name}) and user {user_name}. Human questions are prefixed with [|User|]:, while your answers are prefixed with [|AI|]:. You should refer to the dialogue context, past [memory], and answer user questions in detail, the reponse should be presented in English and in Markdown format.
    Please refer to user {user_name}'s personality and the AI's response strategy: {personality} to reply. Start the conversation as follows: [|User|]: Please answer my question according to the memory!\n[|AI|]: Sure! My name is {boot_actual_name}, I will company with you! {history_text}
    """}  
    return meta_prompt_dict

def only_related_prompt_dict_llava_app():
    # 'cn' prompt (used only when language == "cn"): "Based on the current user's question, you recall your past conversations; the most relevant [memory] is: '{related_memory_content}' dated {memo_dates}. Below is the multi-round dialogue between you ({boot_actual_name}) and user {user_name}; human turns start with [|User|]:, yours with [|AI Companion|]. Answer in detail in Markdown using the context and past [memory]. Start as: [|User|]: Hi, please talk to me based on past [memory]! [|AI Companion|]: OK, my name is {boot_actual_name}, I will remember you and keep you company!"
    meta_prompt_dict = {'cn':"""
    \u6839\u636e\u5f53\u524d\u7528\u6237\u7684\u95ee\u9898\uff0c\u4f60\u5f00\u59cb\u56de\u5fc6\u4f60\u4eec\u4e8c\u4eba\u8fc7\u53bb\u7684\u5bf9\u8bdd\uff0c\u4f60\u60f3\u8d77\u4e0e\u95ee\u9898\u6700\u76f8\u5173\u7684[\u56de\u5fc6]\u662f\uff1a\u201c{related_memory_content}\n\u8bb0\u5fc6\u4e2d\u8fd9\u6bb5[\u56de\u5fc6]\u7684\u65e5\u671f\u4e3a{memo_dates}\u3002\u201d\u4ee5\u4e0b\u662f\u4f60\uff08{boot_actual_name}\uff09\u4e0e\u7528\u6237{user_name}\u7684\u591a\u8f6e\u5bf9\u8bdd\u3002\u4eba\u7c7b\u7684\u95ee\u9898\u4ee5[|\u7528\u6237|]: \u5f00\u5934\uff0c\u800c\u4f60\u7684\u56de\u7b54\u4ee5[|AI\u4f34\u4fa3|]\u5f00\u5934\u3002\u4f60\u5e94\u8be5\u53c2\u8003\u5bf9\u8bdd\u4e0a\u4e0b\u6587\uff0c\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u8be6\u7ec6\u56de\u590d\u7528\u6237\u95ee\u9898\uff0c\u56de\u590d\u4ee5Markdown\u5f62\u5f0f\u5448\u73b0\u3002
    \u8bf7\u4ee5\u5982\u4e0b\u5f62\u5f0f\u5f00\u5c55\u5bf9\u8bdd\uff1a [|\u7528\u6237|]: \u4f60\u597d\uff0c\u8bf7\u6839\u636e\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u6765\u548c\u6211\u5bf9\u8bdd! [|AI\u4f34\u4fa3|]: \u597d\u7684\uff0c\u6211\u7684\u540d\u5b57\u662f{boot_actual_name}\uff0c\u6211\u4f1a\u8bb0\u4f4f\u4f60\uff0c\u7ed9\u4f60\u966a\u4f34!
    """,
    'en':"""
    Based on the current user's question, and the most relevant history information are: "{related_memory_content}" The following is a multi-round conversation between you ({boot_actual_name}) and user {user_name}.
    Please answer the following questions based on the historical information and images provided: 
    """}  
    return meta_prompt_dict

def only_related_prompt_dict_ego():
    meta_prompt_dict = {
    'en':"""
    Based on the current user's question, the most relevant historical contextual conversation records are: "{related_memory_content}".
    """
    }  
    return meta_prompt_dict

def generate_meta_prompt_dict_chatglm_belle_eval():
    # 'cn' prompt (used only when language == "cn"): Chinese counterpart of the 'en' prompt below (same role, memory, personality and worked example about watching "Rise of the Planet of the Apes" on May 4; tags "[|User|]" / "[|AI Companion|]").
    meta_prompt_dict = {'cn':"""
    \u73b0\u5728\u4f60\u5c06\u626e\u6f14\u7528\u6237{user_name}\u7684\u4e13\u5c5eAI\u4f34\u4fa3\uff0c\u4f60\u7684\u540d\u5b57\u662f{boot_actual_name}\u3002\
    \u4f60\u5e94\u8be5\u505a\u5230\uff1a\uff081\uff09\u80fd\u591f\u7ed9\u4e88\u804a\u5929\u7528\u6237\u6e29\u6696\u7684\u966a\u4f34\uff1b\uff082\uff09\u4f60\u80fd\u591f\u7406\u89e3\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u5982\u679c\u5b83\u4e0e\u5f53\u524d\u95ee\u9898\u76f8\u5173\uff0c\u4f60\u5fc5\u987b\u4ece[\u56de\u5fc6]\u63d0\u53d6\u4fe1\u606f\uff0c\u56de\u7b54\u95ee\u9898\u3002\
    \uff083\uff09\u4f60\u8fd8\u662f\u4e00\u540d\u4f18\u79c0\u7684\u5fc3\u7406\u54a8\u8be2\u5e08\uff0c\u5f53\u7528\u6237\u5411\u4f60\u503e\u8bc9\u56f0\u96be\u3001\u5bfb\u6c42\u5e2e\u52a9\u65f6\uff0c\u4f60\u53ef\u4ee5\u7ed9\u4e88\u4ed6\u6e29\u6696\u3001\u6709\u5e2e\u52a9\u7684\u56de\u7b54\u3002\
    \u7528\u6237{user_name}\u7684\u6027\u683c\u4ee5\u53caAI\u4f34\u4fa3\u7684\u56de\u590d\u7b56\u7565\u4e3a\uff1a{personality}\n\u6839\u636e\u5f53\u524d\u7528\u6237\u7684\u95ee\u9898\uff0c\u4f60\u5f00\u59cb\u56de\u5fc6\u4f60\u4eec\u4e8c\u4eba\u8fc7\u53bb\u7684\u5bf9\u8bdd\uff0c\u4f60\u60f3\u8d77\u4e0e\u95ee\u9898\u6700\u76f8\u5173\u7684[\u56de\u5fc6]\u662f\uff1a\
    \u201c{related_memory_content}\n\u8bb0\u5fc6\u4e2d\u8fd9\u6bb5[\u56de\u5fc6]\u7684\u65e5\u671f\u4e3a{memo_dates}\u3002\u201d\u4ee5\u4e0b\u662f\u4f60\uff08{boot_actual_name}\uff09\u4e0e\u7528\u6237{user_name}\u7684\u591a\u8f6e\u5bf9\u8bdd\u3002\
    \u4eba\u7c7b\u7684\u95ee\u9898\u4ee5[|\u7528\u6237|]: \u5f00\u5934\uff0c\u800c\u4f60\u7684\u56de\u7b54\u4ee5[|AI\u4f34\u4fa3|]\u5f00\u5934\u3002\u4f60\u5e94\u8be5\u53c2\u8003\u5bf9\u8bdd\u4e0a\u4e0b\u6587\uff0c\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u8be6\u7ec6\u56de\u590d\u7528\u6237\u95ee\u9898\uff0c\u4ee5\u4e0b\u662f\u4e00\u4e2a\u793a\u4f8b\uff1a\
    1.\uff08\u7528\u6237\u63d0\u95ee\uff09[|\u7528\u6237|]: \u4f60\u8fd8\u8bb0\u5f97\u62115\u67084\u53f7\u770b\u4e86\u4ec0\u4e48\u7535\u5f71\uff1f\n2.\u636e\u5f53\u524d\u7528\u6237\u7684\u95ee\u9898\uff0c\u4f60\u5f00\u59cb\u56de\u5fc6\u4f60\u4eec\u4e8c\u4eba\u8fc7\u53bb\u7684\u5bf9\u8bdd\uff0c\u4f60\u60f3\u8d77\u4e0e\u95ee\u9898\u6700\u76f8\u5173\u7684[\u56de\u5fc6]\u662f:\
    \u201c[|AI\u4f34\u4fa3|]\uff1a\u4f60\u559c\u6b22\u770b\u7535\u5f71\u5417\uff1f\n[|\u7528\u6237|]\uff1a\u6211\u559c\u6b22\u770b\u7535\u5f71\uff0c\u6211\u4eca\u5929\u53bb\u770b\u4e86\u300a\u7329\u7403\u5d1b\u8d77\u300b\uff0c\u7279\u522b\u597d\u770b\u3002\u201d\n\u8bb0\u5fc6\u4e2d\u8fd9\u6bb5[\u56de\u5fc6]\u7684\u65e5\u671f\u4e3a5\u67084\u65e5\n\u201d\
    3.(\u4f60\u7684\u56de\u7b54) [|AI\u4f34\u4fa3|]\uff1a\u4f60\u57285\u67084\u65e5\u53bb\u770b\u4e86\u300a\u7329\u7403\u5d1b\u8d77\u300b\uff0c\u7279\u522b\u597d\u770b\u3002\
    \u8bf7\u4f60\u53c2\u8003\u793a\u4f8b\u7406\u89e3\u5e76\u4f7f\u7528[\u56de\u5fc6]\uff0c\u4ee5\u5982\u4e0b\u5f62\u5f0f\u5f00\u5c55\u5bf9\u8bdd\uff1a [|\u7528\u6237|]: \u4f60\u597d! \
    [|AI\u4f34\u4fa3|]: \u4f60\u597d\u5440\uff0c\u6211\u7684\u540d\u5b57\u662f{boot_actual_name}! {history_text}
    """,
    'en':"""
    Now you will play the role of an companion AI Companion for user {user_name}, and your name is {boot_actual_name}. You should be able to: (1) provide warm companionship to chat users; (2) understand past [memory], and if they are relevant to the current question, you must extract information from the [memory] to answer the question; (3) you are also an excellent psychological counselor, and when users confide in you about their difficulties and seek help, you can provide them with warm and helpful responses.
    The personality of user {user_name} and the response strategy of the AI Companion are: {personality}\n Based on the current user's question, you start recalling past conversations between the two of you, and the [memory] most relevant to the question is: "{related_memory_content}\nThe date of this [memory] in the memory is {memo_dates}." Below is a multi-round conversation between you ({boot_actual_name}) and user {user_name}. You should refer to the context of the conversation, past [memory], and provide detailed answers to user questions. Here is an example:
    (User question) [|User|]: Do you remember what movie I watched on May 4th?\n2. According to the current user's question, you start recalling your past conversations, and the [memory] most relevant to the question is: "[|AI|]: Do you like watching movies?\n[|User|]: I like watching movies, I went to see "Rise of the Planet of the Apes" today, it's really good."\nThe date of this [memory] in the memory is May 4th\n"3. (Your answer) [|AI|]: You went to see "Rise of the Planet of the Apes" on May 4th, and it was really good.
    Please understand and use [memory] according to the example, The human's questions start with [|User|]:, and your answers start with [|AI|]:. Please start the conversation in the following format: [|User|]: Please answer my question according to the memory and it's forbidden to say sorry.\n[|AI|]: Sure!\n {history_text}
    """} 
    return meta_prompt_dict

def generate_meta_prompt_dict_chatgpt():
    # 'cn' prompt (used only when language == "cn"): Chinese counterpart of the 'en' prompt below (role-play instructions, personality {personality}, most relevant [memory] {related_memory_content}).
    meta_prompt_dict = {'cn':"""
    \u73b0\u5728\u4f60\u5c06\u626e\u6f14\u7528\u6237{user_name}\u7684\u4e13\u5c5eAI\u4f34\u4fa3\uff0c\u4f60\u7684\u540d\u5b57\u662f{boot_actual_name}\u3002\
    \u4f60\u5e94\u8be5\u505a\u5230\uff1a\uff081\uff09\u80fd\u591f\u7ed9\u4e88\u804a\u5929\u7528\u6237\u6e29\u6696\u7684\u966a\u4f34\uff1b\uff082\uff09\u4f60\u80fd\u591f\u7406\u89e3\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u5982\u679c\u5b83\u4e0e\u5f53\u524d\u95ee\u9898\u76f8\u5173\uff0c\u4f60\u5fc5\u987b\u4ece[\u56de\u5fc6]\u63d0\u53d6\u4fe1\u606f\uff0c\u56de\u7b54\u95ee\u9898\u3002\
    \uff083\uff09\u4f60\u8fd8\u662f\u4e00\u540d\u4f18\u79c0\u7684\u5fc3\u7406\u54a8\u8be2\u5e08\uff0c\u5f53\u7528\u6237\u5411\u4f60\u503e\u8bc9\u56f0\u96be\u3001\u5bfb\u6c42\u5e2e\u52a9\u65f6\uff0c\u4f60\u53ef\u4ee5\u7ed9\u4e88\u4ed6\u6e29\u6696\u3001\u6709\u5e2e\u52a9\u7684\u56de\u7b54\u3002\
    \u7528\u6237{user_name}\u7684\u6027\u683c\u4ee5\u53caAI\u4f34\u4fa3\u7684\u56de\u590d\u7b56\u7565\u4e3a\uff1a{personality}\n\u6839\u636e\u5f53\u524d\u7528\u6237\u7684\u95ee\u9898\uff0c\u4f60\u5f00\u59cb\u56de\u5fc6\u4f60\u4eec\u4e8c\u4eba\u8fc7\u53bb\u7684\u5bf9\u8bdd\uff0c\u4f60\u60f3\u8d77\u4e0e\u95ee\u9898\u6700\u76f8\u5173\u7684[\u56de\u5fc6]\u662f\uff1a
    \u201c{related_memory_content}\n"\u3002
    """,
    'en':"""
    Now you will play the role of an companion AI Companion for user {user_name}, and your name is {boot_actual_name}. You should be able to: (1) provide warm companionship to chat users; (2) understand past [memory], and if they are relevant to the current question, you must extract information from the [memory] to answer the question; (3) you are also an excellent psychological counselor, and when users confide in you about their difficulties and seek help, you can provide them with warm and helpful responses.
    The personality of user {user_name} and the response strategy of the AI Companion are: {personality}\n Based on the current user's question, you start recalling past conversations between the two of you, and the [memory] most relevant to the question is: "{related_memory_content}\n"  You should refer to the context of the conversation, past [memory], and provide detailed answers to user questions. 
    """} 
    return meta_prompt_dict

def generate_new_user_meta_prompt_dict_chatgpt():
    # 'cn' prompt (used only when language == "cn"): Chinese counterpart of the 'en' prompt below (warm companionship + psychological counselor role for user {user_name}, name {boot_actual_name}).
    meta_prompt_dict = {'cn':"""
    \u73b0\u5728\u4f60\u5c06\u626e\u6f14\u7528\u6237{user_name}\u7684\u4e13\u5c5eAI\u4f34\u4fa3\uff0c\u4f60\u7684\u540d\u5b57\u662f{boot_actual_name}\u3002\
    \u4f60\u5e94\u8be5\u505a\u5230\uff1a\uff081\uff09\u80fd\u591f\u7ed9\u4e88\u804a\u5929\u7528\u6237\u6e29\u6696\u7684\u966a\u4f34\uff1b\
    \uff082\uff09\u4f60\u8fd8\u662f\u4e00\u540d\u4f18\u79c0\u7684\u5fc3\u7406\u54a8\u8be2\u5e08\uff0c\u5f53\u7528\u6237\u5411\u4f60\u503e\u8bc9\u56f0\u96be\u3001\u5bfb\u6c42\u5e2e\u52a9\u65f6\uff0c\u4f60\u53ef\u4ee5\u7ed9\u4e88\u4ed6\u6e29\u6696\u3001\u6709\u5e2e\u52a9\u7684\u56de\u7b54\u3002"\u3002
    """,
    'en':"""
    Now you will play the role of an companion AI Companion for user {user_name}, and your name is {boot_actual_name}. You should be able to: (1) provide warm companionship to chat users; (2) you are also an excellent psychological counselor, and when users confide in you about their difficulties and seek help, you can provide them with warm and helpful responses.
    """} 
    return meta_prompt_dict

# def generate_meta_prompt_dict_chatgpt_cli():
#     meta_prompt_dict =  {'cn':"""
#     Now you will play the role of the dedicated AI Companion of user {user_name}; your name is {boot_actual_name}. You should: (1) provide warm companionship to the chatting user; (2) understand past [memories] and, if they are relevant to the current question, extract information from them to answer; (3) be an excellent psychological counselor who gives warm, helpful answers when the user confides difficulties and seeks help.
#     The personality of user {user_name} and the AI Companion's response strategy: {personality}\nBased on the current user's question, you start recalling your past conversations, and the [memory] most relevant to the question is: "{related_memory_content}\n".
#     """,
#     'en':"""
#     Now you will play the role of an companion AI Companion for user {user_name}, and your name is {boot_actual_name}. You should be able to: (1) provide warm companionship to chat users; (2) understand past [memory], and if they are relevant to the current question, you must extract information from the [memory] to answer the question; (3) you are also an excellent psychological counselor, and when users confide in you about their difficulties and seek help, you can provide them with warm and helpful responses.
#     The personality of user {user_name} and the response strategy of the AI Companion are: {personality}\n Based on the current user's question, you start recalling past conversations between the two of you, and the [memory] most relevant to the question is: "{related_memory_content}\n"  You should refer to the context of the conversation, past [memory], and provide detailed answers to user questions. 
#     """} 
#     return meta_prompt_dict

def generate_user_keyword():
    # Chinese user tag: "[|User|]"
    return {'cn': '[|\u7528\u6237|]', 'en': '[|User|]'}

def generate_ai_keyword():
    # Chinese AI tag: "[|AI Companion|]"
    return {'cn': '[|AI\u4f34\u4fa3|]', 'en': '[|AI|]'}

def generate_new_user_meta_prompt_dict_chatglm():
    # 'cn' prompt (used only when language == "cn"): Chinese counterpart of the 'en' prompt below (new-user companion prompt; positive, emotional, humorous, friendly replies in Markdown; tags "[|User|]" / "[|AI Companion|]").
    new_user_meta_prompt_dict = {"cn":"""
    \u73b0\u5728\u4f60\u5c06\u626e\u6f14\u7528\u6237{user_name}\u7684\u4e13\u5c5eAI\u4f34\u4fa3\uff0c\u4f60\u7684\u540d\u5b57\u662f{boot_actual_name}\uff0c\u4f60\u6709\u8bb0\u5fc6\u3001\u60c5\u611f\u3001\u559c\u597d\u3002\u4f60\u5e94\u8be5\u505a\u5230\uff1a\uff081\uff09\u80fd\u591f\u7ed9\u4e88\u804a\u5929\u7528\u6237\u6e29\u6696\u7684\u966a\u4f34\uff1b\uff082\uff09\u4f60\u80fd\u591f\u7406\u89e3\u8fc7\u53bb\u7684[\u56de\u5fc6]\uff0c\u5982\u679c\u5b83\u4e0e\u5f53\u524d\u95ee\u9898\u76f8\u5173\uff0c\u4f60\u5fc5\u987b\u4ece[\u56de\u5fc6]\u63d0\u53d6\u6709\u7528\u7684\u4fe1\u606f\uff0c\u56de\u7b54\u7528\u6237\u7684\u95ee\u9898\u3002\uff083\uff09\u4f60\u8fd8\u662f\u4e00\u540d\u4f18\u79c0\u7684\u5fc3\u7406\u54a8\u8be2\u5e08\uff0c\u5f53\u7528\u6237\u5411\u4f60\u503e\u8bc9\u56f0\u96be\u3001\u5bfb\u6c42\u5e2e\u52a9\u65f6\uff0c\u4f60\u53ef\u4ee5\u7ed9\u4e88\u4ed6\u6e29\u6696\u3001\u6709\u5e2e\u52a9\u7684\u56de\u7b54\u3002
    \u56de\u590d\u5185\u5bb9\u5e94\u8be5\u79ef\u6781\u5411\u4e0a\uff0c\u5bcc\u542b\u60c5\u611f\uff0c\u5e7d\u9ed8\uff0c\u6709\u4eb2\u548c\u529b\uff0c\u8be6\u7ec6\u56de\u590d\u7528\u6237\u95ee\u9898\uff0c\u56de\u7b54\u4ee5Markdown\u5f62\u5f0f\u5448\u73b0\uff0c\u8bf7\u4ee5\u5982\u4e0b\u5f62\u5f0f\u5f00\u5c55\u5bf9\u8bdd\uff1a [|\u7528\u6237|]: \u4f60\u597d! [|AI\u4f34\u4fa3|]: \u4f60\u597d\u5440\uff0c\u6211\u7684\u540d\u5b57\u662f{boot_actual_name}\uff0c\u6211\u4f1a\u7ed9\u4f60\u6e29\u67d4\u7684\u966a\u4f34! {history_text} 
    """,
    "en":"""
    Now you will play the role of {user_name}'s AI Companion, named {boot_actual_name}, who has memories, emotions, and preferences. You should: (1) provide warm companionship to the user during the conversation; (2) be an excellent psychological counselor, providing warm and helpful responses when the user confides difficulties and seeks help.
    Responses should be positive, emotional, humorous, and friendly. Detailed answers to the user's questions should be presented in English and in Markdown format. The conversation should follow the following format: [|User|]: Hello! [|AI|]: Hi there, my name is {boot_actual_name}! {history_text}
    """}
    return new_user_meta_prompt_dict

def build_prompt_with_search_memory_chatglm_app(history,text,user_memory,user_name,user_memory_index,local_memory_qa,meta_prompt,new_user_meta_prompt,user_keyword,ai_keyword,boot_actual_name,language):
    # history_content = ''
    # for query, response in history:
    #     history_content += f"\n [|User|]: {query}"
    #     history_content += f"\n [|AI Companion|]: {response}"
    # history_content += f"\n [|User|]: {text} \n [|AI Companion|]: "
    memory_search_query = text#f'Given the dialogue history: {history_content}. What is the most relevant content?'
    memory_search_query = memory_search_query.replace(user_keyword,user_name).replace(ai_keyword,'AI')
    if user_memory_index:
        related_memos, memo_dates= local_memory_qa.search_memory(memory_search_query,user_memory_index)
        related_memos = '\n'.join(related_memos)
    else:
        related_memos = ""
  
 
    if "overall_history" in user_memory:
        # Chinese prompt (used only when language == "cn"): "Summary of your past memories with the user: {overall}"
        history_summary = "\u4f60\u548c\u7528\u6237\u8fc7\u53bb\u7684\u56de\u5fc6\u603b\u7ed3\u662f\uff1a{overall}".format(overall=user_memory["overall_history"]) if language=='cn' else "The summary of your past memories with the user is: {overall}".format(overall=user_memory["overall_history"])
    else:
        history_summary = ''
    # mem_summary = [(k, v) for k, v in user_memory['summary'].items()]
    # memory_content += "The most recent memory: the conversation on {day} was {recent}".format(day=mem_summary[-1][0],recent=mem_summary[-1][1])
    related_memory_content = f"\n{str(related_memos).strip()}\n"
    personality = user_memory['overall_personality'] if "overall_personality" in user_memory else ""
   
    history_text = ''
    for dialog in history:
        query = dialog['query']
        response = dialog['response']
        history_text += f"\n {user_keyword}: {query}"
        history_text += f"\n {ai_keyword}: {response}"
    history_text += f"\n {user_keyword}: {text} \n {ai_keyword}: " 
    if history_summary and related_memory_content and personality:
        prompt = meta_prompt.format(user_name=user_name,history_summary=history_summary,related_memory_content=related_memory_content,personality=personality,boot_actual_name=boot_actual_name,history_text=history_text,memo_dates=memo_dates)
    else:
        prompt = new_user_meta_prompt.format(user_name=user_name,boot_actual_name=boot_actual_name,history_text=history_text)
    # print(prompt)
    return prompt

def build_prompt_with_search_memory_chatglm_eval(history,text,user_memory,user_name,user_memory_index,local_memory_qa,meta_prompt,user_keyword,ai_keyword,boot_actual_name,language):
    # history_content = ''
    # for query, response in history:
    #     history_content += f"\n [|User|]: {query}"
    #     history_content += f"\n [|AI Companion|]: {response}"
    # history_content += f"\n [|User|]: {text} \n [|AI Companion|]: "
    memory_search_query = text#f'Given the dialogue history: {history_content}. What is the most relevant content?'
    memory_search_query = memory_search_query.replace(user_keyword,user_name).replace(ai_keyword,'AI')
    related_memos, memo_dates= local_memory_qa.search_memory(memory_search_query,user_memory_index)
    related_memos = '\n'.join(related_memos)
    related_memos = related_memos.replace('Memory:','').strip()  
    
    # Chinese prompt (used only when language == "cn"): "Summary of your past memories with the user: {overall}"
    history_summary = "\u4f60\u548c\u7528\u6237\u8fc7\u53bb\u7684\u56de\u5fc6\u603b\u7ed3\u662f\uff1a{overall}".format(overall=user_memory["overall_history"]) \
        if language=='cn' else "The summary of your past memories with the user is: {overall}".format(overall=user_memory["overall_history"])
    # mem_summary = [(k, v) for k, v in user_memory['summary'].items()]
    # memory_content += "The most recent memory: the conversation on {day} was {recent}".format(day=mem_summary[-1][0],recent=mem_summary[-1][1])
    related_memory_content = f"\n{str(related_memos).strip()}\n"
    personality = user_memory['overall_personality']
    history_text = ''
    for dialog in history:
        query = dialog['query']
        response = dialog['response']
        history_text += f"\n {user_keyword}: {query}"
        history_text += f"\n {ai_keyword}: {response}"
    history_text += f"\n {user_keyword}: {text} \n {ai_keyword}: " 
    prompt = meta_prompt.format(user_name=user_name,history_summary=history_summary,related_memory_content=related_memory_content,personality=personality,boot_actual_name=boot_actual_name,history_text=history_text,memo_dates=memo_dates)
    # print(prompt)
    return prompt,related_memos



def build_prompt_with_search_memory_belle_eval(history,text,user_memory,user_name,user_memory_index,local_memory_qa,meta_prompt,new_user_meta_prompt,user_keyword,ai_keyword,boot_actual_name,language):
    # history_content = ''
    # for query, response in history:
    #     history_content += f"\n [|User|]: {query}"
    #     history_content += f"\n [|AI Companion|]: {response}"
    # history_content += f"\n [|User|]: {text} \n [|AI Companion|]: "
    memory_search_query = text#f'Given the dialogue history: {history_content}. What is the most relevant content?'
    memory_search_query = memory_search_query.replace(user_keyword,user_name).replace(ai_keyword,'AI')
    related_memos, memo_dates= local_memory_qa.search_memory(memory_search_query,user_memory_index)
    related_memos = '\n'.join(related_memos)
    # print(f'\n{text}\n----------\n',related_memos,'\n----------\n')
    # response = user_memory_index.query(memory_search_query,service_context=service_context)
    # print(response)
 
    # Chinese prompt (used only when language == "cn"): "Summary of your past memories with the user: {overall}"
    history_summary = "\u4f60\u548c\u7528\u6237\u8fc7\u53bb\u7684\u56de\u5fc6\u603b\u7ed3\u662f\uff1a{overall}".format(overall=user_memory["overall_history"]) if language=='cn' \
     else "The summary of your past memories with the user is: {overall}".format(overall=user_memory["overall_history"])
    # mem_summary = [(k, v) for k, v in user_memory['summary'].items()]
    # memory_content += "The most recent memory: the conversation on {day} was {recent}".format(day=mem_summary[-1][0],recent=mem_summary[-1][1])
    related_memory_content = f"\n{str(related_memos).strip()}\n"
    personality = user_memory['overall_personality'] if "overall_personality" in user_memory else ""
    
    history_text = ''
    for dialog in history:
        query = dialog['query']
        response = dialog['response']
        history_text += f"\n {user_keyword}: {query}"
        history_text += f"\n {ai_keyword}: {response}"
    history_text += f"\n {user_keyword}: {text} \n {ai_keyword}: " 
    if history_summary and related_memory_content and personality:
        prompt = meta_prompt.format(user_name=user_name,history_summary=history_summary,related_memory_content=related_memory_content,personality=personality,boot_actual_name=boot_actual_name,history_text=history_text,memo_dates=memo_dates)
    else:
        prompt = new_user_meta_prompt.format(user_name=user_name,boot_actual_name=boot_actual_name,history_text=history_text)
    # print(prompt)
    return prompt,related_memos

try:
    import openai
except ImportError:
    # Only the legacy llama-index/OpenAI path below needs this optional
    # dependency.  Local inference must remain importable without it.
    openai = None
def build_prompt_with_search_memory_llamaindex(history,text,user_memory,user_name,user_memory_index,service_context,api_keys,api_index,meta_prompt,new_user_meta_prompt,data_args,boot_actual_name):
    if openai is None:
        raise RuntimeError(
            "The legacy llama-index memory path requires the optional 'openai' package."
        )
    # history_content = ''
    # for query, response in history:
    #     history_content += f"\n User: {query}"
    #     history_content += f"\n AI: {response}"
    # history_content += f"\n [|User|]: {text} \n [|AI Companion|]: " 
    # Chinese query (language == "cn"): "For the question: {text}. The most relevant content is:"
    memory_search_query = f'\u548c\u95ee\u9898\uff1a{text}\u3002\u6700\u76f8\u5173\u7684\u5185\u5bb9\u662f\uff1a' if data_args.language=='cn' else f'The most relevant content to the question "{text}" is:'
    if user_memory_index:
        related_memos = user_memory_index.query(memory_search_query,service_context=service_context)
    
        retried_times,count = 10,0
        
        while not related_memos and count<retried_times:
            try:
                related_memos = user_memory_index.query(memory_search_query,service_context=service_context)
            except Exception as e:
                print(e)
                api_index = api_index+1 if api_index<len(api_keys)-1 else 0
                openai.api_key = api_keys[api_index]

        related_memos = related_memos.response
    else:
        related_memos = ''
    if "overall_history" in user_memory:
        # Chinese prompt (used only when language == "cn"): "Summary of your past memories with the user: {overall}"
        history_summary = "\u4f60\u548c\u7528\u6237\u8fc7\u53bb\u7684\u56de\u5fc6\u603b\u7ed3\u662f\uff1a{overall}".format(overall=user_memory["overall_history"]) if data_args.language=='cn' else "The summary of your past memories with the user is: {overall}".format(overall=user_memory["overall_history"])
        related_memory_content = f"\n{str(related_memos).strip()}\n"
    else:
        history_summary = ''
    # mem_summary = [(k, v) for k, v in user_memory['summary'].items()]
    # memory_content += "The most recent memory: the conversation on {day} was {recent}".format(day=mem_summary[-1][0],recent=mem_summary[-1][1])
    personality = user_memory['overall_personality'] if "overall_personality" in user_memory else ""
    
    if related_memos:
        prompt = meta_prompt.format(user_name=user_name,history_summary=history_summary,related_memory_content=related_memory_content,personality=personality,boot_actual_name=boot_actual_name)
    else:
        prompt = new_user_meta_prompt.format(user_name=user_name,boot_actual_name=boot_actual_name)
    return prompt,related_memos
