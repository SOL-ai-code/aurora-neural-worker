import os,secrets,threading,random
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from .aurora_engine import AuroraEngine
from .store import Store

app=FastAPI(title='Aurora V2 - Research Backend',docs_url=None,redoc_url=None,openapi_url=None)
app.state.engine=None
app.state.store=None
app.state.lock=threading.Lock()

def verify(x_aurora_token:str|None):
    expected=os.getenv('AURORA_WORKER_TOKEN','')
    if not expected or not x_aurora_token or not secrets.compare_digest(x_aurora_token,expected):
        raise HTTPException(401,'Unauthorized')

def services():
    if app.state.engine is None: app.state.engine=AuroraEngine()
    if app.state.store is None: app.state.store=Store()
    return app.state.engine,app.state.store

def start_own_episode(e,s):
    seed=random.SystemRandom().randrange(1000000,2000000000)
    z,_,summaries=e.new_episode(seed)
    rid=s.create_run(seed,e.sha256)
    s.save_episode(rid,e.encode_memory(z),summaries,e.sha256)
    return rid,z,len(summaries)

class Question(BaseModel):
    question:str=Field(min_length=1,max_length=1000)

@app.get('/api/health')
def health():
    # Probe process and PyTorch checkpoint without invoking Supabase.
    e,_ = services()
    return {'status':'running','model':'experiment-017','model_loaded':bool(e.sha256),
            'sha256':e.sha256,'mode':'synthetic visual-memory research','general_chat':False}

@app.get('/api/status')
def status(x_aurora_token:str|None=Header(None)):
    verify(x_aurora_token)
    e,s=services()
    return {'model':e.version,'sha256':e.sha256,'recent':s.recent(),'supported_questions':e.questions(),'memory_mode':'Supabase persistent compact visual codes','limits':'Restricted synthetic environment, not open-ended chat'}

@app.post('/api/experience')
def experience(x_aurora_token:str|None=Header(None)):
    verify(x_aurora_token)
    with app.state.lock:
        e,s=services()
        rid,z,steps=start_own_episode(e,s)
        return {'run_id':rid,'steps':steps,'memory_bytes':z.nbytes,'message':'New synthetic visual experience stored in Aurora Supabase history. Model weights are unchanged.'}

@app.post('/api/ask')
def ask(request:Question,x_aurora_token:str|None=Header(None)):
    verify(x_aurora_token)
    with app.state.lock:
        e,s=services()
        latest=s.fetch_latest()
        if latest is None:
            rid,z,_=start_own_episode(e,s)
            latest=({'run_id':rid},e.encode_memory(z))
        run,memory=latest
        result=e.answer(e.decode_memory(memory),request.question)
        s.log_question(run['run_id'],request.question,result['answer'],result['supported'])
        return dict(run_id=run['run_id'],**result)

@app.post('/api/chat')
def chat(request:Question, x_aurora_token:str|None=Header(None)):
    """Restricted experimental-model response; unsupported questions never masquerade as learned speech."""
    verify(x_aurora_token)
    with app.state.lock:
        e,s=services()
        latest=s.fetch_latest()
        if latest is None:
            rid,z,_=start_own_episode(e,s)
            latest=({'run_id':rid},e.encode_memory(z))
        run,memory=latest
        result=e.answer(e.decode_memory(memory), request.question)
        s.log_question(run['run_id'],request.question,result['answer'],result['supported'])
        return {'model':'experiment017',**result}

@app.post('/api/frame')
def frame(request:dict, x_aurora_token:str|None=Header(None)):
    verify(x_aurora_token)
    return {'analyzed':False,'answer':'I received a shared frame, but my current visual model was trained on synthetic panels and cannot understand ordinary webcam frames reliably.'}