import asyncio
import json
from typing import Optional
from pathlib import Path
import traceback

from fastapi import FastAPI, Query, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from reasoning.slm_reasoner import SLMReasoner
from .playback_backend import EpisodePlayer


app = FastAPI(title="Cerebrum Dashboard")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

slm_reasoner: Optional[SLMReasoner] = None
episode_player: Optional[EpisodePlayer] = None


@app.get("/")
async def root():
    return FileResponse(Path(__file__).parent / "web_frontend" / "index.html")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
    }


@app.get("/api/playback/video")
async def get_video(episode_id: str = Query(...)):
    global episode_player
    
    if episode_player is None:
        from fastapi.responses import Response
        return Response(status_code=404)
    
    episode = None
    for ep in episode_player.episodes:
        if ep['id'] == episode_id:
            episode = ep
            break
    
    if episode is None:
        from fastapi.responses import Response
        return Response(status_code=404)
    
    from pathlib import Path
    ep_path = Path(episode['path'])
    video_file = ep_path / "video.mp4"
    
    if not video_file.exists():
        from fastapi.responses import Response
        return Response(status_code=404, content=f"Video not found: {video_file}")
    
    return FileResponse(
        video_file,
        media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=3600"}
    )


@app.get("/api/playback/frame")
async def get_frame(episode_id: str = Query(...), frame_num: int = Query(...), size: int = Query(256)):
    global episode_player
    
    if episode_player is None:
        from fastapi.responses import Response
        return Response(status_code=404)
    
    episode = None
    for ep in episode_player.episodes:
        if ep['id'] == episode_id:
            episode = ep
            break
    
    if episode is None:
        from fastapi.responses import Response
        return Response(status_code=404)
    
    from pathlib import Path
    from PIL import Image
    import io
    
    ep_path = Path(episode['path'])
    frames_dir = ep_path / "frames"
    if not frames_dir.exists():
        frames_dir = ep_path
    
    frame_files = sorted(frames_dir.glob("frame_*.png"))
    if frame_num >= len(frame_files) or frame_num < 0:
        from fastapi.responses import Response
        return Response(status_code=404)
    
    frame_file = frame_files[frame_num]
    
    if size > 0:
        img = Image.open(frame_file)
        img.thumbnail((size, size), Image.Resampling.LANCZOS)
        
        img_bytes = io.BytesIO()
        img.convert('RGB').save(img_bytes, format='JPEG', quality=85, optimize=True)
        img_bytes.seek(0)
        
        from fastapi.responses import Response
        return Response(
            content=img_bytes.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"}
        )
    else:
        return FileResponse(
            frame_file,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"}
        )


@app.get("/api/playback/load")
async def load_playback(recording_dir: str = Query("./outputs")):
    global episode_player
    try:
        episode_player = EpisodePlayer(recording_dir)
        episodes = episode_player.list_episodes()
        return {
            "status": "ok",
            "episodes": episodes,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/playback/metrics")
async def get_metrics(episode_id: str = Query(...), step: int = Query(0)):
    global episode_player
    
    if episode_player is None:
        return {"status": "error", "message": "No episode loaded"}
    
    try:
        episode = None
        for ep in episode_player.episodes:
            if ep['id'] == episode_id:
                episode = ep
                break
        
        if episode is None:
            return {"status": "error", "message": f"Episode {episode_id} not found"}
        
        from pathlib import Path
        metrics_file = Path(episode['path']) / "metrics.json"
        
        if not metrics_file.exists():
            return {"status": "error", "message": "metrics.json not found"}
        
        with open(metrics_file) as f:
            metrics_data = json.load(f)
        
        timesteps = metrics_data.get('timesteps', [])
        if step >= len(timesteps):
            return {"status": "ok", "metrics": {
                'step': step,
                'reward': 0.0,
                'distance_to_goal': 0.0,
            }}
        
        step_metrics = timesteps[step]
        
        metrics = {
            'step': step_metrics.get('step_num', step),
            'reward': step_metrics.get('reward', 0.0),
            'distance_to_goal': step_metrics.get('distance_to_goal', 0.0),
        }
        
        return {
            "status": "ok",
            "metrics": metrics
        }
    except Exception as e:
        print(f"[METRICS] Error getting metrics: {e}")
        traceback.print_exc()
        return {"status": "ok", "metrics": {
            'step': step,
            'reward': 0.0,
            'distance_to_goal': 0.0,
        }}


@app.get("/api/playback/reasoning")
async def get_reasoning(episode_id: str = Query(...), step: int = Query(0)):
    global episode_player, slm_reasoner
    
    if episode_player is None:
        return {"status": "error", "message": "No episode loaded"}
    
    if slm_reasoner is None:
        return {"status": "ok", "reasoning": f"[Step {step}] SLM not enabled"}
    
    try:
        episode = None
        for ep in episode_player.episodes:
            if ep['id'] == episode_id:
                episode = ep
                break
        
        if episode is None:
            return {"status": "error", "message": f"Episode {episode_id} not found"}
        
        from pathlib import Path
        metrics_file = Path(episode['path']) / "metrics.json"
        
        if not metrics_file.exists():
            return {"status": "error", "message": "metrics.json not found"}
        
        with open(metrics_file) as f:
            metrics_data = json.load(f)
        
        timesteps = metrics_data.get('timesteps', [])
        if step >= len(timesteps):
            return {"status": "ok", "reasoning": None}
        
        step_metrics = timesteps[step]
        
        metrics = {
            'step': step_metrics.get('step_num', step),
            'total_steps': metrics_data.get('total_steps', len(timesteps)),
            'reward': step_metrics.get('reward', 0.0),
            'cumulative_reward': step_metrics.get('cumulative_reward', 0.0),
            'distance_to_goal': step_metrics.get('distance_to_goal', 0.0),
            'success': metrics_data.get('success', False),
        }
        
        episode_context = {
            'episode_id': episode_id,
            'total_steps': metrics['total_steps'],
            'success': metrics['success'],
        }
        
        print(f"[REASONING] Generating for step {step}, metrics: {metrics}")
        reasoning = slm_reasoner.generate_reasoning(metrics, episode_context)
        print(f"[REASONING] Generated: {reasoning[:100]}...")
        
        return {
            "status": "ok",
            "reasoning": f"[Step {step}/{metrics['total_steps']}]\n\n{reasoning}",
            "metrics": metrics
        }
    except Exception as e:
        print(f"[REASONING] Error getting reasoning: {e}")
        traceback.print_exc()
        return {"status": "ok", "reasoning": f"[Step {step}] Error: {str(e)}"}


@app.post("/api/playback/start_episode")
async def playback_start_episode(episode_id: int = Query(0)):
    global episode_player
    if episode_player is None:
        return {"status": "error", "message": "No playback loaded"}
    
    if episode_player.load_episode(episode_id):
        return {"status": "ok", "episode_id": episode_id}
    return {"status": "error", "message": "Invalid episode ID"}


@app.get("/api/playback/stream")
async def playback_stream(request: Request):
    global episode_player, slm_reasoner
    
    async def event_generator():
        print(f"[STREAM] Stream requested. episode_player: {episode_player}, current_episode: {episode_player.current_episode if episode_player else 'N/A'}")
        
        if episode_player is None or episode_player.current_episode is None:
            error_msg = 'No episode loaded'
            print(f"[STREAM] ERROR: {error_msg}")
            yield f"data: {json.dumps({'type': 'error', 'message': error_msg})}\n\n"
            return
        
        print(f"[STREAM] Sending connected message")
        yield f"data: {json.dumps({'type': 'connected'})}\n\n"
        
        print(f"[STREAM] Starting playback stream for episode: {episode_player.current_episode['id']}")
        
        try:
            last_reasoning_step = -1
            reasoning_interval = 5
            
            while True:
                frame_data = episode_player.get_frame()
                if frame_data is None:
                    print("[STREAM] No more frames, ending stream")
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    break
            
                current_step = frame_data['metrics']['step']
                step_info = f"[Step {current_step}/{frame_data['metrics']['total_steps']}] Episode: {frame_data['episode_id']}"
                
                print(f"[STREAM] Processing step {current_step}")
                reasoning_text = step_info
                
                if slm_reasoner is not None and current_step > 0 and (current_step - last_reasoning_step >= reasoning_interval):
                    print(f"[STREAM] Generating SLM reasoning for step {current_step}")
                    try:
                        episode_context = {
                            'episode_id': frame_data['episode_id'],
                            'total_steps': frame_data['metrics']['total_steps'],
                            'success': frame_data['metrics']['success'],
                        }
                        loop = asyncio.get_event_loop()
                        slm_reasoning = await loop.run_in_executor(
                            None,
                            slm_reasoner.generate_reasoning,
                            frame_data['metrics'],
                            episode_context
                        )
                        reasoning_text = f"{step_info}\n\n{slm_reasoning}"
                        last_reasoning_step = current_step
                        print(f"[STREAM] Generated reasoning: {slm_reasoning[:100]}...")
                    except Exception as e:
                        print(f"[STREAM] Error generating SLM reasoning: {e}")
                        traceback.print_exc()
                        reasoning_text = step_info
                
                base_url = str(request.base_url).rstrip('/')
                frame_url = f"{base_url}/api/playback/frame?episode_id={frame_data['episode_id']}&frame_num={frame_data.get('frame_num', episode_player.current_frame)}&size=256"
                
                event_data = {
                    "type": "step",
                    "frame": frame_url,
                    "metrics": frame_data['metrics'],
                    "reasoning": reasoning_text,
                }
                
                print(f"[STREAM] Sending step data for step {current_step}")
                yield f"data: {json.dumps(event_data)}\n\n"
                
                if not episode_player.next_frame():
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    break
                
                await asyncio.sleep(0.1)
        except Exception as e:
            print(f"Error in playback stream: {e}")
            traceback.print_exc()
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    
    return StreamingResponse(
        event_generator(), 
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
