"""Aurora experiment engine: original Experiment 016 model, restricted QA vocabulary.
Does not claim general language, self-awareness, or autonomous unsupervised thought.
"""
import base64
import hashlib
import io
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'model'))
import experiment_016 as ex
import base_015 as b
from .language_020 import Language020
from .dialogue_022 import DialogueInference022
from .vision_025 import VisualMemory025

class AuroraEngine:
    def __init__(self):
        torch.set_num_threads(2)
        self.version = 'Experiment 017 / continued Experiment 016 neural speech'
        self.model = ex.QA()
        ckpt = torch.load(BASE / 'model' / 'qa_continued_017.pt', map_location='cpu', weights_only=True)
        self.model.load_state_dict(ckpt['model'])
        self.model.eval()
        self.visual_predictor = ex.Perception()
        self.visual_predictor.load_state_dict(torch.load(BASE / 'model' / 'pixel_predictor_017.pt', map_location='cpu', weights_only=True)['model'])
        self.visual_predictor.eval()
        self.sha256 = hashlib.sha256((BASE / 'model' / 'qa_continued_017.pt').read_bytes()).hexdigest()
        # The visual encoder and long-term visual codes remain the original 017.
        # Only the neural language head advances. Reversible fallback if model file is unavailable.
        self.language = None
        self.language_error = None
        try:
            self.language = Language020(BASE / "model" / "checkpoints" / "language_020.pt")
            self.version = self.language.version
        except Exception as exc:
            self.language_error = type(exc).__name__ + ": " + str(exc)[:140]
            self.version = "Experiment 017 fallback (Experiment 020 checkpoint unavailable)"
        self._last_checkpoint_poll = time.monotonic()
        self._remote_etag = None
        self.remote_checkpoint_error = None
        self._remote_checkpoint_url = (
            "https://raw.githubusercontent.com/SOL-ai-code/"
            "aurora-neural-worker/main/model/checkpoints/language_020.pt"
        )
        # Experiment 022 adds a trainable dialogue subsystem inside this same
        # Aurora process. The visual encoder and existing history are untouched.
        self.dialogue = None
        self.dialogue_error = None
        self._dialogue_etag = None
        self._dialogue_last_poll = time.monotonic()-290
        self._dialogue_remote_url = (
            "https://raw.githubusercontent.com/SOL-ai-code/"
            "aurora-neural-worker/main/model/checkpoints/dialogue_022.pt"
        )
        saved = BASE / "model" / "checkpoints" / "dialogue_022.pt"
        if saved.exists():
            try:
                self.dialogue = DialogueInference022(saved)
            except Exception as exc:
                self.dialogue_error = type(exc).__name__ + ": " + str(exc)[:100]
        # One Aurora gains a new versioned image-understanding pathway.
        # NEVER feed its learned feature axes to the original 017 encoder.
        self.vision025 = None
        self.vision025_error = None
        try:
            self.vision025 = VisualMemory025(
                BASE / "model" / "checkpoints" / "visual_lessons_025c.pt"
            )
        except Exception as exc:
            self.vision025_error = type(exc).__name__ + ": " + str(exc)[:140]


    def refresh_language_if_available(self, force=False):
        """Check the public GitHub approved checkpoint, without creating a second Aurora.

        Runs at most once per five minutes per live worker, even when a
        healthcheck calls it. Network failures never replace the current
        language model or change the Supabase memory representation.
        """
        now = time.monotonic()
        if not force and now - self._last_checkpoint_poll < 300:
            return False
        self._last_checkpoint_poll = now
        headers = {"User-Agent": "Aurora-Visual-Memory-Research/1.0",
                   "Cache-Control": "no-cache"}
        if self._remote_etag:
            headers["If-None-Match"] = self._remote_etag
        try:
            req = urllib.request.Request(self._remote_checkpoint_url, headers=headers)
            with urllib.request.urlopen(req, timeout=5) as response:
                raw = response.read(4_500_001)
                if len(raw)>4_500_000:
                    raise ValueError("Remote model size exceeds safe limit")
                remote_etag = response.headers.get("ETag")
            fingerprint = hashlib.sha256(raw).hexdigest()
            if self.language and fingerprint==self.language.checkpoint_sha256:
                self._remote_etag = remote_etag
                self.remote_checkpoint_error = None
                return False
            upgraded = Language020.from_bytes(raw)
            # Only accept complete, compatible, neural checkpoint tensors.
            self.language = upgraded
            self.language_error = None
            self.version = upgraded.version
            self._remote_etag = remote_etag
            self.remote_checkpoint_error = None
            return True
        except urllib.error.HTTPError as exc:
            if exc.code==304:
                self.remote_checkpoint_error = None
                return False
            self.remote_checkpoint_error = "GitHub HTTP " + str(exc.code)
        except Exception as exc:
            self.remote_checkpoint_error = type(exc).__name__ + ": " + str(exc)[:100]
        return False


    def refresh_dialogue_if_available(self, force=False):
        """Load only a complete 022 neural dialogue checkpoint and swap atomically."""
        now=time.monotonic()
        if not force and now-self._dialogue_last_poll<300:
            return False
        self._dialogue_last_poll=now
        headers={"User-Agent":"Aurora-Dialogue-Research/1.0","Cache-Control":"no-cache"}
        if self._dialogue_etag: headers["If-None-Match"]=self._dialogue_etag
        try:
            request=urllib.request.Request(self._dialogue_remote_url,headers=headers)
            with urllib.request.urlopen(request,timeout=5) as response:
                data=response.read(5_000_001)
                etag=response.headers.get("ETag")
            if len(data)>5_000_000:raise ValueError("Dialogue checkpoint exceeds size limit")
            if self.dialogue and hashlib.sha256(data).hexdigest()==self.dialogue.checkpoint_sha256:
                self._dialogue_etag=etag
                return False
            loaded=DialogueInference022.from_bytes(data)
            self.dialogue=loaded
            self.dialogue_error=None
            self._dialogue_etag=etag
            return True
        except urllib.error.HTTPError as exc:
            if exc.code==304:return False
            self.dialogue_error="GitHub HTTP "+str(exc.code)
        except Exception as exc:
            self.dialogue_error=type(exc).__name__+": "+str(exc)[:110]
        return False


    def new_episode(self, seed: int):
        # Separate Aurora history. Nothing is sampled from Sol or old Aurora states.
        events = b.event_sequence(seed, 73, 16)
        labels, history = b.state_and_answers(events)
        labels = np.concatenate([labels, np.array([ex.causal_answer(events, history)], dtype=np.int64)])
        actions = b.render_story(events, split=7300000 + seed)
        states = np.stack([ex.state_panel(h[2], h[3]) for h in history])
        with torch.no_grad():
            z = self.model.visual.latent(torch.from_numpy(actions), torch.from_numpy(states)).numpy().astype(np.float16)
        # Save intermediate features only: 16 frames x 96 values, no original pixels.
        # Visual prediction model was trained separately from speech; the latest
        # predictor cannot be substituted for the QA visual encoder without
        # an additional controlled transfer experiment.
        summaries = []
        verb_names = {0: 'take', 1: 'move', 2: 'ask'}
        for i, e in enumerate(events):
            v, actor, target, dest = map(int, e)
            summaries.append(f'Observed event {i+1}: visual {verb_names.get(v, "other")} panel; actor {actor}; visual time {i+1}.')
        return z, labels, summaries

    def answer(self, code: np.ndarray, question: str):
        self.refresh_language_if_available()
        if self.language is not None:
            return self.language.answer(code, question)
        norm = ' '.join(question.strip().lower().replace('?', ' ?').split())
        # Model was trained on these prompts. Do not silently treat arbitrary user queries as supported.
        acceptable = []
        for task in range(ex.TOTAL_TASKS):
            if task == ex.TOTAL_TASKS - 1:
                prompts = ex.EXTRA_QUESTIONS + [ex.EXTRA_ALT]
            else:
                prompts = b.QUESTIONS[task] + [b.ALT_QUESTIONS[task]]
            for prompt in prompts:
                acceptable.append((' '.join(prompt.lower().split()), task))
        import difflib
        match = sorted(((difflib.SequenceMatcher(None, norm, s).ratio(), task) for s,task in acceptable),reverse=True)
        if not match or match[0][0] < .84:
            return {'answer': "I haven't learned to answer that type of question yet. Try one of the supported experiment questions.", 'supported': False, 'confidence': None}
        task = match[0][1]
        q = ex.encode(ex.EXTRA_QUESTIONS[0] if task == ex.TOTAL_TASKS - 1 else b.QUESTIONS[task][0],ex.MAXQ)
        with torch.no_grad():
            _, words = self.model.speak(torch.from_numpy(code.astype(np.float32))[None],torch.from_numpy(q)[None])
        return {'answer': ex.decode(words[0].numpy()), 'supported': True, 'question_type': task, 'confidence': None}

    def chat_answer(self, code: np.ndarray, question: str, context):
        # Routing selects the neural sub-network; neither branch retrieves
        # an answer template from source code at inference time.
        self.refresh_dialogue_if_available()
        tokens=set(__import__("re").findall(r"[a-z]+",str(question).lower()))
        visual_actor=bool(tokens.intersection({"ada","ben","cara"}))
        visual_story=bool(tokens.intersection({"ball","book"})) and bool(
            tokens.intersection({"who","where","held","holding","asked","took","moved",
                                "last","first","end","scene","story","ending","observed"}))
        if visual_actor or visual_story:
            return self.answer(code,question)
        if self.dialogue is not None:
            return self.dialogue.answer(question,context)
        # Until trained conversational weights exist, retain the validated 021
        # visual branch and its honest unsupported-question behavior.
        return self.answer(code,question)

    def observe_visual(self, image_b64: str, question: str):
        if self.vision025 is None:
            return {"model": "aurora-025c-unavailable", "supported": False,
                    "answer": "My visual learning network is temporarily unavailable."}
        return self.vision025.observe(image_b64, question)

    def recall_visual(self, memory, question: str):
        if self.vision025 is None:
            return {"model": "aurora-025c-unavailable", "supported": False,
                    "answer": "My visual learning network is temporarily unavailable."}
        return self.vision025.recall(memory, question)

    def questions(self):
        if self.language is not None:
            return self.language.questions()
        return [ex.EXTRA_QUESTIONS[0] if i == ex.TOTAL_TASKS - 1 else b.QUESTIONS[i][0] for i in range(ex.TOTAL_TASKS)]

    @staticmethod
    def encode_memory(z):
        return {'latent_b64': base64.b64encode(np.ascontiguousarray(z,dtype=np.float16).tobytes()).decode('ascii'),
                'shape': list(z.shape), 'codec':'float16'}

    @staticmethod
    def decode_memory(record):
        shape=record['shape']; raw=base64.b64decode(record['latent_b64'],validate=True)
        arr=np.frombuffer(raw,dtype=np.float16).reshape(shape)
        if len(shape)!=2 or shape[1]!=96 or shape[0] not in range(1,33):
            raise ValueError('Invalid stored visual-memory shape')
        return arr.copy()