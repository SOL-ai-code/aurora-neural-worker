# Aurora Neural Memory Worker

Trained experimental visual-memory neural worker for the Aurora project. The API reads compressed mental-image representations from Supabase and answers a restricted synthetic-story question set using the Experiment 017 model. It is not yet a general-purpose LLM or live-video understanding system.

Railway deploys from the root Dockerfile. The public DreamHost frontend communicates through the Supabase Edge Function, not directly with this service. No secrets or credentials are committed to GitHub.
