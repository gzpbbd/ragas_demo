from ragflow_sdk import RAGFlow, Agent
import re
import json

def remove_tags(input_string):
    # 使用正则表达式匹配<think>和</think>之间的内容，并替换为空字符串。注意整个 str 中含有换行符，需要使用 re.DOTALL 来匹配。
    
    pattern1 = r'<think>.*?</think>'
    result_string = re.sub(pattern1, '', input_string, flags=re.DOTALL) # 替换掉<think>和</think>之间的内容
    pattern2 = r'##\d+?\$\$'
    result_string = re.sub(pattern2, '', result_string, flags=re.DOTALL) # 替换掉##0$$和##1$$等内容
    return result_string

rag_object = RAGFlow(api_key="ragflow-ZlMmE1YTIyNzdlZjExZjBiZTQwMDY3Mm", base_url="http://localhost")
AGENT_id = "26e72c14683411f084f7725e7685c9ee"
agent = rag_object.list_agents(id = AGENT_id)[0]
session = agent.create_session()    


questions = [
    "杭州有哪些景点",
    "这些景点各自有什么特点",
    "西溪湿地在哪里",
    "黄龙洞呢"
]

answers = [
    "杭州著名景点有西湖、灵隐寺、雷峰塔、千岛湖、宋城、西溪湿地等。",
    "西湖以美丽的湖光山色著称，灵隐寺是著名的佛教胜地，雷峰塔有丰富的历史文化，千岛湖水质清澈，宋城展示宋代文化，西溪湿地拥有丰富的湿地生态。",
    "西溪湿地位于杭州西部，是中国首个国家级城市湿地公园，距离市中心约10公里。",
    "黄龙洞位于湖南省张家界附近，是一个以溶洞景观为主的旅游景点，因钟乳石形态丰富多样而闻名。"
]

dataset = []
for question, answer in zip(questions, answers):
    print("\n===== 问题 ====\n")
    print(question)
    print("\n===== 答案 ====\n")
    retrieved_contexts = []
    final_answer = ""
    cont = ""
    for ans in session.ask(question, stream=True):
        final_answer = ans.content
        print(ans.content[len(cont):], end='', flush=True)
        cont = ans.content
        if ans.reference is not None:
            print("reference not None")
            for ref in ans.reference:
                retrieved_contexts.append(ref['content'])
    final_answer = remove_tags(final_answer)

    print("\n===== 最终结果 ====\n")
    print("问题：", question)
    print("最终答案：", final_answer)
    print("检索到的上下文：", retrieved_contexts)

    dataset.append(
        {
            "user_input":question,
            "response":final_answer,
            "retrieved_contexts":retrieved_contexts,
            "reference":answer
        }
    )


with open("ragflow_dataset.json", "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=4)