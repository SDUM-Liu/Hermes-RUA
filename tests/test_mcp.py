import sys
import tempfile
import unittest
from mcp import Client, StdioServerParameters


class DesktopClient(unittest.IsolatedAsyncioTestCase):
    async def test_stdio_discovery_and_call(self):
        with tempfile.TemporaryDirectory() as home:
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "embodied.mcp_server"],
                env={"EMBODIED_HOME": home},
            )
            async with Client(params) as client:
                listing = await client.list_tools()
                self.assertIn("embodied_state", [t.name for t in listing.tools])
                result = await client.call_tool("embodied_state", {"arm": "left"})
                self.assertEqual(result.structured_content["result"]["source"], "fake")
