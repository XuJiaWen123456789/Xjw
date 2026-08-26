from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.parent

# 定义项目的目录结构
DATA_DIR = ROOT_DIR / "data"
PRE_TRAINED_DIR = ROOT_DIR / "pretrained"
CHECKPOINT_DIR = ROOT_DIR / "checkpoint"

MYSQL_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': 'infini_rag_flow',
    'database': 'mall',
    'charset': 'utf8mb4'
}

NEO4J_CONFIG = {
    'uri': 'neo4j://localhost:7474',
    'user': 'neo4j',
    'password': 'xjw5001200133'
}