import requests
import base64 
import cv2 as cv
import ollama
import time 
import numpy as np

from openai import OpenAI

def send_to_vllm(model, img, prompt):
    openai_api_key = "EMPTY"
    openai_api_base = "https://wants-detailed-answered-whom.trycloudflare.com/v1"
    openai_api_base = "https://notified-shoe-concern-digital.trycloudflare.com/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )

    _, buffer = cv.imencode('.jpg', img)
    img_as_text = base64.b64encode(buffer).decode("UTF-8")


    try:
        chat_completion_from_base64 = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_as_text}"},
                        },
                    ],
                }
            ],
            model=model,
            max_completion_tokens=128,
        )

        #print(chat_completion_from_base64)

        result = chat_completion_from_base64.choices[0].message.content
        return result

    except Exception as ex:
        return "Failed with exception: " + str(ex)
    

MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
MODEL = "RedHatAI/Qwen2.5-VL-72B-Instruct-quantized.w8a8"
IMG = cv.imread("car.jpg", cv.IMREAD_COLOR)
PROMPT = "What is the color of the car in the image. Return the color only."

times = []

for i in range(100):

    start = time.time()

    result = send_to_vllm(MODEL, IMG, PROMPT)

    end = time.time()
    print(result)
    times.append(end-start)

print(f"Model: {MODEL} | Time: {np.mean(times)}")
