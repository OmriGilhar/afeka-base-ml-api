import asyncio
import aiohttp
import time
import pandas as pd
import plotly.express as px
from datetime import datetime

API_URL = "http://localhost:8000/api/v1"

async def send_request(session, request_id, gpt_uuid):
    payload = {
        "gpt_uuid": gpt_uuid,
        "prompt": f"Request {request_id}: Tell me a very short fact about space.",
        "history": []
    }
    
    start_time = time.time()
    # Record the moment the request was sent
    request_sent_at = datetime.now()
    
    async with session.post(f"{API_URL}/generate", json=payload) as response:
        result = await response.json()
        end_time = time.time()
        
        return {
            "request_id": f"Req {request_id}",
            "start_time": start_time,
            "end_time": end_time,
            "duration": end_time - start_time,
            "sent_at": request_sent_at
        }

async def run_benchmark():
    # 1. Setup: Allocate a temporary GPT for the test
    async with aiohttp.ClientSession() as session:
        async with session.post(f"{API_URL}/allocate", json={"system_prompt": "Expert"}) as resp:
            data = await resp.json()
            uuid = data["gpt_uuid"]

        print(f"🚀 Starting Stress Test with UUID: {uuid}")
        
        # 2. Fire 15 Parallel Requests
        tasks = [send_request(session, i, uuid) for i in range(15)]
        results = await asyncio.gather(*tasks)
        
        # 3. Process Data
        df = pd.DataFrame(results).sort_values("end_time")
        
        # 4. Create the "Latency Ladder" Plotly Graph
        fig = px.timeline(
            df, 
            x_start=pd.to_datetime(df['start_time'], unit='s'), 
            x_end=pd.to_datetime(df['end_time'], unit='s'), 
            y="request_id",
            color="duration",
            title="Stateless LLM Queue: The Latency Ladder",
            labels={"duration": "Duration (s)", "request_id": "Request ID"},
            template="plotly_dark", # Matches your presentation theme!
            color_continuous_scale=px.colors.sequential.Electric
        )

        fig.update_layout(xaxis_title="Timeline (Real-time Sequence)", yaxis_title="Concurrent Requests")
        
        # Save and Show
        print("📊 Visualization complete. Opening 'stress_report.html'...")
        fig.write_html("stress_report.html")
        fig.show()

if __name__ == "__main__":
    asyncio.run(run_benchmark())