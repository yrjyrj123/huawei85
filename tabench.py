import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from dynaconf import Dynaconf
from openai import OpenAI

import datakit

settings = Dynaconf(settings_files=["settings.yaml"])


def load_tasks(jsonl_path):
    data = []
    with open(jsonl_path, "r") as f:
        for line in f:
            task = json.loads(line)
            data.append(task)
    return list(sorted(data, key=lambda x: x["id"]))


class TBAgent:
    def __init__(self, task):
        self._history = []
        self._client = OpenAI(base_url=settings.deepseek_base_url,
                              api_key=settings.deepseek_api_key)
        self._model = "deepseek-reasoner"
        self._task = task

    def invoke_llm(self, message, history=None):
        if history is None:
            history = []
        if type(message) is list:
            history.extend(message)
        else:
            history.append(message)
        chat_completion = self._client.chat.completions.create(
            model=self._model,
            messages=history,
            temperature=0
        )
        response_message = chat_completion.choices[0].message
        history.append({"role": response_message.role, "content": response_message.content})
        return response_message.content, history

    def run(self):
        data = self._task["table"]

        data = datakit.data_normalize(data)
        data = datakit.data_clean(data)
        data = datakit.data_transform(data)
        hint, analysis_history = datakit.data_analysis(data, self._task["question"])

        messages = [{"role": "user", "content": self._task["instruction"]}]
        if hint is not None:
            messages.append({"role": "user", "content": f"以下列可能更重要：\n{hint}"})
        try:
            content, self._history = self.invoke_llm(messages, self._history)
        except Exception as e:
            content = str(e)

        result = {"model_name": self._model, "prediction": content,
                  "llm_history": self._history,
                  "analysis_history": analysis_history}
        result.update(self._task)

        return result


def main():
    tasks = list(load_tasks("/app/InfiAgent/data/TableBench_DP.jsonl"))
    responses = []
    with ThreadPoolExecutor(max_workers=64) as executor:
        future_to_task = {executor.submit(lambda x: TBAgent(x).run(), t): t for t in tasks}
        for future in as_completed(future_to_task):
            responses.append(future.result())

    f = open("./result/tabench_result.jsonl", "w")
    for item in sorted(responses, key=lambda x: x["id"]):
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.flush()


if __name__ == '__main__':
    main()
