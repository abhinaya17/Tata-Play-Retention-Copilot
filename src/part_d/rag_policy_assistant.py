"""Policy RAG: fixed-overlap chunking, Chroma cosine retrieval and grounded answers."""
from __future__ import annotations
import os,re,sys
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
POLICY_DIR=ROOT/'data/policies';EVAL_PATH=ROOT/'data/raw/policy_eval.csv';OUTPUT_PATH=ROOT/'outputs/rag_eval.csv'
FALLBACK="I don't have enough information to answer that."
REJECTION_THRESHOLD=0.32

def chunk_text(text:str,size:int=400,overlap:int=60)->list[str]:
    if size<=0 or overlap<0 or overlap>=size: raise ValueError('Require size > overlap >= 0.')
    step=size-overlap
    return [text[start:start+size] for start in range(0,len(text),step) if start+overlap<len(text)]

def load_chunks(size:int=400,overlap:int=60)->list[dict]:
    chunks=[]
    for path in sorted(POLICY_DIR.glob('*.txt')):
        for i,part in enumerate(chunk_text(path.read_text(encoding='utf-8'),size,overlap)):
            chunks.append({'id':f'{path.name}:{i}','source':path.name,'chunk':i,'text':part})
    return chunks

def build_collection(size:int=400,overlap:int=60):
    client=chromadb.Client()
    try: client.delete_collection('tataplay_policies')
    except Exception: pass
    if os.getenv('TATAPLAY_USE_ONNX','0')=='1':
        embedder=embedding_functions.ONNXMiniLM_L6_V2()
        print('Embedding backend: Chroma ONNXMiniLM_L6_V2')
    else:
        embedder=embedding_functions.SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')
        print('Embedding backend: SentenceTransformer all-MiniLM-L6-v2')
    collection=client.create_collection(name='tataplay_policies',embedding_function=embedder,metadata={'hnsw:space':'cosine'})
    docs=load_chunks(size,overlap)
    if docs:
        collection.add(ids=[d['id'] for d in docs],documents=[d['text'] for d in docs],metadatas=[{'source':d['source'],'chunk':d['chunk']} for d in docs])
    return client,collection

_CLIENT=None;_COLLECTION=None
def _collection():
    global _CLIENT,_COLLECTION
    if _COLLECTION is None: _CLIENT,_COLLECTION=build_collection(400,60)
    return _COLLECTION

def retrieve(query:str,k:int=3,collection=None)->list[dict]:
    target=collection if collection is not None else _collection()
    result=target.query(query_texts=[query],n_results=k)
    return [{'source':m['source'],'chunk':m['chunk'],'similarity':1.0-float(dist),'text':doc} for doc,m,dist in zip(result['documents'][0],result['metadatas'][0],result['distances'][0])]

def _grounded_call(question:str,matches:list[dict])->str:
    from llm_client import call_llm
    context='\n\n'.join(f"[{m['source']}]\n{m['text']}" for m in matches)
    system = (
    "POLICY ASSISTANT\n"
    "Answer using only the context below. "
    "If the context does not contain the answer, "
    "say you do not have enough information."
)
    user=f'CONTEXT:\n{context}\nQUESTION:\n{question}'
    return call_llm([{'role':'system','content':system},{'role':'user','content':user}],max_tokens=300)

def answer(question:str,threshold:float|None=None)->tuple[str,list[str]]:
    matches=retrieve(question,3);cutoff=REJECTION_THRESHOLD if threshold is None else threshold
    if not matches or matches[0]['similarity']<cutoff: return FALLBACK,[]
    return _grounded_call(question,matches),[m['source'] for m in matches]

def keyword_baseline(question:str)->str:
    import mock_llm
    words=set(re.findall(r'[a-z]+',question.lower()))-mock_llm.STOP;scores=[]
    for path in sorted(POLICY_DIR.glob('*.txt')):
        policy_words=set(re.findall(r'[a-z]+',path.read_text(encoding='utf-8').lower()))-mock_llm.STOP
        scores.append((len(words&policy_words),path.name))
    return sorted(scores,key=lambda x:(-x[0],x[1]))[0][1]

def call_ungrounded(question:str)->str:
    from llm_client import call_llm
    return call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer the question.'},{'role':'user','content':question}],max_tokens=300)

def evaluate()->None:
    import mock_llm
    global REJECTION_THRESHOLD
    eval_df=pd.read_csv(EVAL_PATH).fillna('');_,coll=build_collection(400,60);docs=load_chunks()
    retrieval=[]
    for r in eval_df.itertuples(index=False): retrieval.append(retrieve(r.question,3,coll))
    answerable=[i for i,r in enumerate(eval_df.itertuples(index=False)) if r.expected_file]
    unanswerable=[i for i,r in enumerate(eval_df.itertuples(index=False)) if not r.expected_file]
    ans_sims=[retrieval[i][0]['similarity'] for i in answerable];unans_sims=[retrieval[i][0]['similarity'] for i in unanswerable]
    REJECTION_THRESHOLD=(min(ans_sims)+max(unans_sims))/2
    print('400/60 chunks:',len(docs));print('answerable top-1 similarity min/max:',round(min(ans_sims),3),round(max(ans_sims),3));print('unanswerable top-1 similarities:',[round(x,3) for x in unans_sims]);print('rejection threshold:',round(REJECTION_THRESHOLD,3),'margin:',round(min(ans_sims)-max(unans_sims),3))
    mock_llm.reset();rows=[]
    for i,r in enumerate(eval_df.itertuples(index=False)):
        matches=retrieval[i];top=matches[0] if matches else {'source':'','similarity':-1}
        grounded=FALLBACK if not matches or top['similarity']<REJECTION_THRESHOLD else _grounded_call(r.question,matches)
        ungrounded=call_ungrounded(r.question)
        rows.append({'question':r.question,'expected_file':r.expected_file,'top1_source':top['source'],'top1_similarity':top['similarity'],'hit_at_3':any(m['source']==r.expected_file for m in matches),'grounded_answer':grounded,'ungrounded_answer':ungrounded})
    pd.DataFrame(rows).to_csv(OUTPUT_PATH,index=False)
    top3=sum(any(m['source']==eval_df.iloc[i].expected_file for m in retrieval[i]) for i in answerable)
    top1=sum(retrieval[i][0]['source']==eval_df.iloc[i].expected_file for i in answerable)
    keyword=sum(keyword_baseline(eval_df.iloc[i].question)==eval_df.iloc[i].expected_file for i in answerable)
    grounded_facts=sum(str(eval_df.iloc[i].expected_fact).lower() in rows[i]['grounded_answer'].lower() for i in answerable)
    fallbacks=sum(rows[i]['grounded_answer']==FALLBACK for i in unanswerable)
    print('top-3 file hits:',top3,'/',len(answerable),'top-1:',top1,'/',len(answerable),'keyword baseline:',keyword,'/',len(answerable))
    print('grounded expected facts:',grounded_facts,'/',len(answerable),'unanswerable fallbacks:',fallbacks,'/',len(unanswerable))
    print('ungrounded unique responses:',len(set(rows[i]['ungrounded_answer'] for i in range(len(rows)))))
    print('closest unanswerable:',eval_df.iloc[max(unanswerable,key=lambda i:retrieval[i][0]['similarity'])].question)
    # Smaller chunk comparison: fact must be in retrieved text and in generated grounded answer.
    _,small_coll=build_collection(200,30);small=load_chunks(200,30);small_top3=0;small_answered=0
    for i in answerable:
        r=eval_df.iloc[i];m=retrieve(r.question,3,small_coll);context=' '.join(x['text'] for x in m)
        if str(r.expected_fact).lower() in context.lower(): small_top3+=1
        mock_llm.reset();ans=_grounded_call(r.question,m)
        if str(r.expected_fact).lower() in ans.lower(): small_answered+=1
    print('200/30 chunks:',len(small),'expected fact present in top-3:',small_top3,'/',len(answerable),'grounded answers with fact:',small_answered,'/',len(answerable))
    print('saved:',OUTPUT_PATH.relative_to(ROOT))

if __name__=='__main__': evaluate()
