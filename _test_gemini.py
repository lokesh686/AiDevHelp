"""Quick test to verify Gemini integration works end-to-end."""
import asyncio, traceback, sys
sys.path.insert(0, '.')

async def main():
    from mcp import MCPClient
    from tools import ALL_TOOLS
    from memory.vector_store import create_memory_store
    from agents import CodingAgent
    from config import get_settings

    s = get_settings()
    print(f"Provider: {s.llm_provider}")
    print(f"Model:    {s.get_llm_model()}")
    print(f"Key set:  {bool(s.gemini_api_key)}")

    mcp = MCPClient()
    mcp.register_many(ALL_TOOLS)
    print(f"Tools registered: {len(mcp.list_tools())}")

    # Test schema generation
    schemas = mcp.tools_for_gemini()
    print(f"Gemini schemas: {len(schemas)} tools")

    mem = create_memory_store('memory')
    agent = CodingAgent(mcp, mem)

    print("\nSending test message...")
    try:
        result = await agent.run("Just say hi back in one sentence. Don't use any tools.")
        print(f"\n✅ SUCCESS!")
        print(f"Response:   {result.response}")
        print(f"Iterations: {result.iterations}")
        print(f"Tokens:     {result.tokens_used}")
    except Exception as e:
        print(f"\n❌ ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()

asyncio.run(main())
