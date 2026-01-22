import asyncio
import aiohttp
import time
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

API_URL = "http://localhost:8000/api/v1"
TEST_DURATION = 20  # Seconds

async def fetch_one(session, gpt_uuid, results):
    """Sends a single request and records completion time"""
    payload = {
        "gpt_uuid": gpt_uuid,
        "prompt": "Tell me a 1-sentence joke.",
        "history": []
    }
    try:
        start = time.time()
        async with session.post(f"{API_URL}/generate", json=payload) as response:
            await response.json()
            end = time.time()
            results.append({
                "finish_time": end,
                "latency": end - start
            })
    except Exception as e:
        print(f"Error: {e}")

async def run_load_test():
    async with aiohttp.ClientSession() as session:
        # 1. Setup
        async with session.post(f"{API_URL}/allocate", json={"system_prompt": "Helpful"}) as resp:
            data = await resp.json()
            uuid = data["gpt_uuid"]

        print(f"⏱️ Starting 20s Load Test (Stateless Throughput)...")
        results = []
        test_start = time.time()
        
        # 2. Continuous Loop for 20 Seconds
        # We use a semaphore to limit concurrent requests so we don't overwhelm the Mac's socket limit
        # while keeping the GPU worker busy.
        sem = asyncio.Semaphore(5) 
        
        async def worker():
            while time.time() - test_start < TEST_DURATION:
                async with sem:
                    await fetch_one(session, uuid, results)

        # Launch 5 parallel 'streams' of requests
        await asyncio.gather(*[worker() for _ in range(5)])

        # 3. Process Data
        df = pd.DataFrame(results)
        df['relative_time'] = df['finish_time'] - test_start
        df = df.sort_values('relative_time')
        df['cumulative_requests'] = range(1, len(df) + 1)

        # 4. Visualization
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # Add Cumulative Requests Line
        fig.add_trace(
            go.Scatter(x=df['relative_time'], y=df['cumulative_requests'], 
                       name="Cumulative Requests", line=dict(color='#00F2FF', width=4)),
            secondary_y=False,
        )

        # Add Latency Scatter
        fig.add_trace(
            go.Scatter(x=df['relative_time'], y=df['latency'], 
                       name="Request Latency (s)", mode='markers', marker=dict(color='#BC13FE', opacity=0.5)),
            secondary_y=True,
        )

        fig.update_layout(
            title=f"Sustained Load Test (20s) - Total Processed: {len(df)}",
            xaxis_title="Time into Test (Seconds)",
            template="plotly_dark",
            paper_bgcolor="#0D0D12",
            plot_bgcolor="#0D0D12"
        )

        fig.write_html("load_test_report.html")
        print(f"✅ Finished! Total requests processed: {len(df)}")
        print("📊 Report saved to 'load_test_report.html'")
        fig.show()

if __name__ == "__main__":
    asyncio.run(run_load_test())