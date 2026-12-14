"""Aurora v2 storage through the existing Supabase Edge Function.

The Railway worker never needs a database service-role key. Aurora's public site
can remain login-free; this worker-to-Edge bridge uses a server-side token only.
"""
import os
import json
import urllib.request
import urllib.error

class Store:
    def __init__(self):
        url = os.environ.get('AURORA_MEMORY_BRIDGE_URL', '').strip()
        if not url:
            supabase = os.environ.get('SUPABASE_URL', '').rstrip('/')
            url = supabase + '/functions/v1/aurora-v2-public' if supabase else ''
        self.url = url
        self.token = os.environ.get('AURORA_WORKER_TOKEN', '')
        if not self.url or not self.token:
            raise RuntimeError('AURORA_WORKER_TOKEN and the Aurora Edge bridge URL are required')

    def request(self, action, **data):
        body = json.dumps({'op':action, **data}).encode('utf-8')
        req = urllib.request.Request(
            self.url + '?action=worker-data',
            data=body,
            headers={
                'content-type': 'application/json',
                'x-aurora-worker-token': self.token,
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=16) as resp:
                result = json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'Aurora memory bridge HTTP {exc.code}: {exc.read(400).decode(errors="replace")}') from None
        if not isinstance(result, dict) or not result.get('ok', False):
            raise RuntimeError('Aurora memory bridge did not confirm success')
        return result.get('data')

    def create_run(self, seed, model_sha):
        value = self.request('create_run', seed=int(seed), sha256=model_sha)
        return value['run_id']

    def save_episode(self, rid, encoded, summaries, sha):
        self.request('save_episode', run_id=rid, encoded=encoded, summaries=summaries, sha256=sha)

    def fetch_latest(self):
        value = self.request('fetch_latest')
        if not value:
            return None
        return value['run'], value['memory']

    def log_question(self, rid, question, answer, supported):
        self.request('log_question', run_id=rid, question=str(question)[:1000], answer=str(answer)[:5000], supported=bool(supported))

    def recent(self):
        return self.request('recent')