import os
import json
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()
api_key=os.getenv("DEEPSEEK_API_KEY")
client = OpenAI(api_key=api_key,base_url="https://api.deepseek.com")

def get_paper_count(topic):
    data= {"RAG":34,"Agent":67,"MCP":90}
    return data.get(topic, 0)
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_paper_count",
            "description": "查询本地文献库中某个研究主题的论文数量",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "研究主题，例如 RAG、Agent、MCP",
                    }
                },
                "required": ["topic"],
            },
        },
    }
] 
messages=[{"role":"user","content":"我的本地文献库里 RAG 和 MCP 一共有多少篇论文？哪个更多？"}]


step=0
while step<5:
    step+=1
    print(f"---第{step}轮请求deepseek---")

    response=client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        tools=tools,    
    )
    msg=response.choices[0].message
#情况1：模型不需要调工具了 --> 答案齐了，跳出循环
    if not msg.tool_calls:
        print("\n最终回答：")
        print(msg.content)
        break

#情况2：模型申请调用工具-->计入历史，把所有申请逐个执行完
    messages.append(msg)
    for tool_call in msg.tool_calls:
        args = json.loads(tool_call.function.arguments)
        result = get_paper_count(args["topic"])
        print(f"执行工具get_paper_count( {args}), 结果: {result}")

        messages.append({"role":"tool","tool_call_id":tool_call.id,"content":str(result)})





