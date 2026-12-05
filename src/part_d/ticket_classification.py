"""LangChain prompt experiments for deterministic support-ticket classification."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import pandas as pd
import mock_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import llm_client
LABELS={"billing","signal","plan_change","cancellation"}

def invoke_prompt(prompt_value):
    """Convert LangChain messages to the shared offline chat client."""
    messages=[]
    for m in prompt_value.to_messages():
        messages.append({"role":"user" if m.type=="human" else m.type,"content":m.content})
    return llm_client.call_llm(messages,max_tokens=100)

def build_chain(system_prompt:str):
    """Compose ChatPromptTemplate, the local model function and string parser."""
    prompt=ChatPromptTemplate.from_messages([("system",system_prompt),("human","{ticket_text}")])
    return prompt|invoke_prompt|StrOutputParser()

def run_prompt(tickets:pd.DataFrame,system_prompt:str):
    """Run one prompt over the readable ticket rows after resetting mock state."""
    mock_llm.reset();llm_client.reset_stats();chain=build_chain(system_prompt)
    return [chain.invoke({"ticket_text":str(r.text)}) for r in tickets.itertuples(index=False)]

def main():
    """Run weak, zero-shot and few-shot experiments and persist predictions."""
    tickets=pd.read_csv(ROOT/"data/raw/tickets.csv").fillna("")
    examples=pd.read_csv(ROOT/"data/raw/few_shot_examples.csv").fillna("")
    readable=tickets[tickets.text.astype(str).str.strip().ne("")&tickets.text.astype(str).str.strip().ne("...")].copy()
    weak="TICKET CLASSIFIER. Classify the ticket."
    strong=("TICKET CLASSIFIER\nYou are a customer support ticket classification assistant. Classify the customer's ticket into exactly one of these four allowed labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.")
    few=strong+"\nExamples:\n"+"\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for r in examples.itertuples(index=False))
    all_predictions={};rate_counts={}
    for name,prompt in [("weak",weak),("zero_shot",strong),("few_shot",few)]:
        values=run_prompt(readable,prompt);all_predictions[name]=values;rate_counts[name]=llm_client.RATE_LIMIT_RECOVERIES
        valid=[i for i,v in enumerate(values) if v.strip().lower() in LABELS];correct=sum(values[i].strip().lower()==readable.iloc[i].true_category for i in valid)
        print(f"{name}: {len(valid)} valid / {correct} correct / {len(readable)}; recovered rate limits={rate_counts[name]}")
    full=pd.DataFrame({"ticket_id":readable.ticket_id,"true_category":readable.true_category,"zero_shot":all_predictions["zero_shot"],"few_shot":all_predictions["few_shot"]})
    full.to_csv(ROOT/"outputs/ticket_classification.csv",index=False)
    wrong=full[full.few_shot!=full.true_category];print("few-shot misclassifications:");print(wrong.to_string(index=False));print("saved: outputs/ticket_classification.csv")
if __name__=="__main__": main()
