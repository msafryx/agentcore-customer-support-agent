#!/usr/bin/env bash
# Diagnose Test 3 (Knowledge Base) and Test 6 (Browser) in one go.
# Run from the starter folder:
#   cd ~/cd14763-project-starter/starter && bash diagnose.sh 2>&1 | tee diagnose.log
# Then send back diagnose.log (or a screenshot of it).
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
export AGENTCORE_SUPPRESS_RECOMMENDATION=1

KB_ID=$($PY -c "import ast;print([ast.literal_eval(n.value) for n in ast.parse(open('main.py').read()).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='KB_ID'][0])")
AGENT_ID=$($PY -c "import yaml;c=yaml.safe_load(open('.bedrock_agentcore.yaml'));print(c['agents'][c['default_agent']]['bedrock_agentcore']['agent_id'])")
LOG_GROUP="/aws/bedrock-agentcore/runtimes/${AGENT_ID}-DEFAULT"
SINCE=$(( ($(date +%s) - 3*3600) * 1000 ))

echo "== 1. Who am I (credentials still valid?)"
aws sts get-caller-identity --query Arn --output text

echo; echo "== 2. Knowledge Base $KB_ID status"
aws bedrock-agent get-knowledge-base --knowledge-base-id "$KB_ID" \
  --query 'knowledgeBase.{status:status,type:knowledgeBaseConfiguration.type,storage:storageConfiguration.type,failure:failureReasons}' --output json

echo; echo "== 3. Data source and last sync (ingestion job)"
for DS in $(aws bedrock-agent list-data-sources --knowledge-base-id "$KB_ID" --query 'dataSourceSummaries[].dataSourceId' --output text); do
  echo "data source $DS"
  aws bedrock-agent list-ingestion-jobs --knowledge-base-id "$KB_ID" --data-source-id "$DS" \
    --query 'ingestionJobSummaries[0].{status:status,stats:statistics}' --output json
done

echo; echo "== 4. Retrieve with YOUR credentials"
aws bedrock-agent-runtime retrieve --knowledge-base-id "$KB_ID" \
  --retrieval-query text="What are the benefits of the Platinum loyalty tier?" \
  --query 'retrievalResults[0].content.text' --output text 2>&1 | head -15

echo; echo "== 5. Same tool code as the agent, run locally"
$PY -c "import main; print(main.search_knowledge_base(query='Platinum loyalty tier benefits')[:600])" 2>&1 | grep -v WARNING | tail -15

echo; echo "== 6. Errors in the deployed agent's logs (last 3 hours)"
aws logs filter-log-events --log-group-name "$LOG_GROUP" --start-time "$SINCE" \
  --filter-pattern '?"retrieve failed" ?Traceback ?Exception ?AccessDenied ?"Connection closed" ?playwright ?Playwright ?browser' \
  --query 'events[].message' --output text 2>&1 | tr '\t' '\n' | grep -vE '^\s*$' | tail -40

echo; echo "== 7. Browser tool run locally (uses the real AgentCore Browser service)"
$PY - <<'EOF' 2>&1 | grep -v WARNING | tail -20
from strands_tools.browser import AgentCoreBrowser
b = AgentCoreBrowser(region="us-east-1")
s = "diagnose-session"
for action in (
    {"type": "init_session", "session_name": s, "description": "diagnose"},
    {"type": "navigate", "session_name": s, "url": "https://www.udacity.com"},
    {"type": "evaluate", "session_name": s, "script": "document.title"},
    {"type": "close", "session_name": s},
):
    r = b.browser({"action": action})
    print(action["type"], "->", str(r)[:300])
EOF
echo; echo "== done"
