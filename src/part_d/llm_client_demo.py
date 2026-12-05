"""Reproduce the supplied mock endpoint's required client demonstrations."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import mock_llm,llm_client

def raw_post(url,headers,payload):
    """Post directly to the mock and return its response for protocol checks."""
    return mock_llm.post(url,headers=headers,json=payload,timeout=30)

def main():
    """Show authentication, URL, truncation, memory and retry demonstrations."""
    mock_llm.reset();r=raw_post(mock_llm.URL,{}, {'model':'openai/gpt-4o-mini','messages':[{'role':'user','content':'hello'}]});print('missing authorization:',r.status_code)
    mock_llm.reset();r=raw_post('https://wrong.example/chat',{'Authorization':'Bearer x'},{'model':'openai/gpt-4o-mini','messages':[{'role':'user','content':'hello'}]});print('wrong URL:',r.status_code)
    mock_llm.reset();r=raw_post(mock_llm.URL,{'Authorization':'Bearer x'},{'model':'openai/gpt-4o-mini','messages':[{'role':'user','content':'Tell me a detailed story about a subscriber.'}],'max_tokens':3});print('finish_reason with max_tokens=3:',r.json()['choices'][0]['finish_reason'])
    mock_llm.reset();print('no memory:',llm_client.call_llm([{'role':'user','content':'What is my name?'}]))
    mock_llm.reset();print('same-conversation memory:',llm_client.call_llm([{'role':'user','content':'My name is Asha.'},{'role':'assistant','content':'Nice to meet you, Asha.'},{'role':'user','content':'What is my name?'}]))
    mock_llm.reset();llm_client.reset_stats()
    for _ in range(30): llm_client.call_llm([{'role':'user','content':'Say hello.'}],max_tokens=20)
    print('30 calls; recovered rate limits:',llm_client.RATE_LIMIT_RECOVERIES,'total mock calls:',mock_llm._state['calls'])
if __name__=='__main__': main()
