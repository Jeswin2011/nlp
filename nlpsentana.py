from config import HF_API_KEY
import requests

def classify_text(text):
    API_URL="https://router.huggingface.co/hf-inference/models/distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    headers={"Authorization":f"Bearer {HF_API_KEY}"}
    payload={"inputs":text}
    response=requests.post(API_URL,headers=headers,json=payload)
    return response.json()

if __name__=="__main__":
    userinput=input("Enter text")
    result=classify_text(userinput)
    print(result[0][0]["label"])
    if result[0][0]["label"]=="POSITIVE" and result[0][0]["score"]>0.5:
        print(f"The text is {result[0][0]["label"]} with a score of {result[0][0]["score"]}")
    elif result[0][0]["label"]=="NEGATIVE" and result[0][0]["score"]<0.5:
        print(f"The text is {result[0][0]["label"]} with a score of {result[0][0]["score"]}")
    else:
        print("Its  neutral score is 0")