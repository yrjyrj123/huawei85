import json
import os.path
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dynaconf import Dynaconf
from openai import OpenAI
import pandas as pd
import shutil

import datakit

settings = Dynaconf(settings_files=["settings.yaml"])


def load_tasks(ids=None):
    data = {}
    with open("/app/InfiAgent/examples/DA-Agent/data/da-dev-questions.jsonl", "r") as f:
        for line in f:
            task = json.loads(line)
            data[task["id"]] = task

    if ids is not None:
        data = {k: v for k, v in data.items() if k in ids}

    return sorted(data.values(), key=lambda x: x["id"])


def extract_python(text):
    pattern = r"```python(.*?)```"
    match = re.search(pattern, text, re.DOTALL)

    if match:
        code = match.group(1).strip()
        return code
    else:
        return None


class DAAgent:
    def __init__(self, task):
        self._history = []
        self._reformat_history = []
        self._client = OpenAI(base_url=settings.aliyun_base_url,
                              api_key=settings.aliyun_api_key)
        self._model = "qwen3-coder-plus"

        self._python_output = None
        self._response = None
        self._task = task

        self._code = None
        self._llm_code = None

    def run_code(self, data_path="/app/InfiAgent/examples/DA-Agent/data/da-dev-tables"):
        tmpdir = tempfile.mkdtemp()
        with open(os.path.join(tmpdir, "code.py"), "w") as f:
            f.write(self._code)
        shutil.copy(os.path.join(data_path, self._task["file_name"]), os.path.join(tmpdir, self._task["file_name"]))

        result = subprocess.run(
            ["python3", "code.py"],
            cwd=tmpdir,
            capture_output=True,
            text=True
        )

        return None if len(result.stderr) == 0 else result.stderr, result.stdout

    def reformat(self):
        if self._python_output is None or len(self._python_output) == 0:
            self._response = ""
        else:
            demons = """\Format{{
            @shapiro_wilk_statistic[test_statistic]
            @shapiro_wilk_p_value[p_value]
            where "test_statistic" is a number between 0 and 1 representing the Shapiro-Wilk test statistic. Rounding off the answer to two decimal places.
            where "p_value" is a number between 0 and 1 representing the p-value from the Shapiro-Wilk test. Rounding off the answer to four decimal places.
            }}
            \Answer{{
            @shapiro_wilk_statistic[0.56]
            @shapiro_wilk_p_value[0.0002]   
            }}
    
            \Format{{
            @total_votes_outliers_num[outlier_num]
            where "outlier_num" is an integer representing the number of values considered outliers in the 'total_votes' column.
            }}
            \Answer{{
            @total_votes_outliers[10]   
            }}
            """

            reformat_template = """You should strictly follow the output requirements in the Format part. Here're some examples: 
            {demons}. 
            Your answer should contain all the \"@answer_name[answer]\" in the order mentioned, each \"answer\" should be in the range of value as required. 
            The format requirements of this question is:
            {format}. Please give your answer:"""

            messages = [{"role": "user", "content": self._task["question"]},
                        {"role": "assistant", "content": self._python_output[:4096]},
                        {"role": "user", "content":
                            reformat_template.format(demons=demons, format=self._task["format"])}]

            chat_completion = self._client.chat.completions.create(model=self._model,
                                                                   messages=messages, temperature=0)
            response_message = chat_completion.choices[0].message
            self._reformat_history.extend(messages)
            self._reformat_history.append({"role": response_message.role, "content": response_message.content})
            self._response = response_message.content

    def invoke_llm(self, message):
        if type(message) is list:
            self._history.extend(message)
        else:
            self._history.append(message)
        chat_completion = self._client.chat.completions.create(
            model=self._model,
            messages=self._history,
            temperature=0
        )
        response_message = chat_completion.choices[0].message
        self._history.append({"role": response_message.role, "content": response_message.content})
        return response_message.content

    def run(self):
        data = pd.read_csv("/app/InfiAgent/examples/DA-Agent/data/da-dev-tables/" + self._task['file_name'])
        data = datakit.data_normalize(data)
        data = datakit.data_clean(data)
        data = datakit.data_transform(data)
        hint, analysis_history = datakit.data_analysis(data, self._task["question"])

        prompt = f"Question: {self._task['question']}\n{self._task['constraints']}\n"
        messages = [{"role": "system",
                     "content": f"User uploaded the following files: {self._task['file_name']}"},
                    {"role": "user", "content": prompt},
                    {"role": "user", "content": f"以下列可能更重要：\n{hint}"},
                    {"role": "user", "content": "你只需要输出一段用于解决问题的python代码"}]
        self._llm_code = self.invoke_llm(messages)

        for _ in range(10):
            self._code = extract_python(self._llm_code)
            if self._code is None:
                self._llm_code = self.invoke_llm(
                    {"role": "user", "content": "检查你是否生成了代码，并重新生成。"})
                continue
            else:
                stderr, self._python_output = self.run_code()
                if stderr is not None:
                    prompt = (
                        "代码运行出错，你需要根据错误信息重新生成代码。\n"
                        "错误信息为:\n"
                        f"{stderr[:4096]}"
                    )
                    self._llm_code = self.invoke_llm({"role": "user", "content": prompt})
                    continue
                else:
                    break

        self.reformat()
        result = self._task.copy()
        result["response"] = self._response
        result["llm_history"] = self._history
        result["python_output"] = self._python_output
        result["analysis_history"] = analysis_history
        result["code"] = self._code
        result["reformat_history"] = self._reformat_history

        return result


def main():
    tasks = list(load_tasks())
    responses = []
    with ThreadPoolExecutor(max_workers=8) as executor:  # 根据 CPU/IO 调整线程数
        future_to_task = {executor.submit(lambda x: DAAgent(x).run(), t): t for t in tasks}
        for future in as_completed(future_to_task):
            responses.append(future.result())

    f = open("./result/dabench_result.jsonl", "w")
    for item in sorted(responses, key=lambda x: x["id"]):
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.flush()


if __name__ == '__main__':
    main()
