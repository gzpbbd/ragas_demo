from ragas import SingleTurnSample
from ragas.metrics import BleuScore
import os
from getpass import getpass
from langchain_community.llms import Tongyi
from ragas.metrics import AspectCritic

from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper


os.environ["DASHSCOPE_API_KEY"] = "sk-"

# test_data = {
#     "user_input": "总结以下文本\n该公司在 2024 年第三季度实现了 8% 的增长，主要得益于亚洲市场的强劲表现。该地区的销售额对整体增长做出了显著贡献。分析师将这一成功归因于战略性的市场营销和产品本地化。预计亚洲市场的积极趋势将在下个季度继续。",
#     "response": "该公司在 2024 年第三季度增长 8%，主要得益于有效的营销策略和产品本地化，预计下季度将继续增长。",
# }


# # llm = Tongyi(model="qwen-max")
llm = ChatOpenAI(model="qwen3-235b-a22b", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", api_key=os.environ["DASHSCOPE_API_KEY"],extra_body={"enable_thinking": False})
evaluator_llm = LangchainLLMWrapper(llm)

metric = AspectCritic(name="summary_accuracy",llm=evaluator_llm, definition="Verify if the summary is accurate.")
# test_data = SingleTurnSample(**test_data)
# result = metric.single_turn_score(test_data)
# print(result)

# # result = llm.invoke("用50个字左右阐述生命的意义")
# # print(result)
from datasets import load_dataset
from ragas import EvaluationDataset
from ragas import evaluate

eval_dataset = load_dataset("explodinggradients/earning_report_summary",split="train")
eval_dataset = EvaluationDataset.from_hf_dataset(eval_dataset)
print("Features in dataset:", eval_dataset.features())
print("Total samples in dataset:", len(eval_dataset))

results = evaluate(eval_dataset, metrics=[metric])
print(results)