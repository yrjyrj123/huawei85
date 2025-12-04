import random
import pandas as pd
from dynaconf import Dynaconf
from openai import OpenAI
from toon_format import encode

settings = Dynaconf(settings_files=["settings.yaml"])

client = OpenAI(base_url=settings.deepseek_base_url,
                api_key=settings.deepseek_api_key)


def data_clean(data: list[dict], n=5) -> list[dict]:
    return random.sample(data, min(n, len(data)))


def data_normalize(data: pd.DataFrame | dict) -> list[dict]:
    if type(data) == pd.DataFrame:
        return data.to_dict(orient="records")
    elif type(data) == dict:
        result = []
        for item in data["data"]:
            obj = {}
            for c, d in zip(data["columns"], item):
                obj[c] = d
            result.append(obj)
        return result
    else:
        raise Exception("不支持的数据格式!")


def data_transform(data: list[dict]) -> str:
    return encode(data)


def data_analysis(data: str, question) -> tuple[str | None, list]:
    messages = [
        {"role": "user", "content": f"根据问题和数据，判断哪些列更重要，只需要输出列名，如果有多个列名，用','分割。\n"
                                    f"问题为：\n{question}\n"
                                    f"数据为：\n{data}\n"}]
    try:
        chat_completion = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            temperature=0
        )
        response_message = chat_completion.choices[0].message
        messages.append({"role": response_message.role, "content": response_message.content})
        return response_message.content, messages
    except:
        return None, messages
