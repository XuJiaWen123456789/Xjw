####################处理完后可以删除###########################
import sys
from pathlib import Path
# 将项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
############################################################

from datasets import load_dataset
from transformers import AutoTokenizer
from configs import config

def process_data(model, save_path):
    """
    拼写纠错数据集预处理
    :param model: 预训练模型路径，bert-base-chinese
    :param save_path: 处理完成数据集保存路径
    """
    # 获取原始csv文本数据集
    dataset = load_dataset(
        'csv',
        data_files=str(config.DATA_DIR / 'spell_check' / 'raw' / 'data.txt'),
        delimiter=' ',
        header=None,
        column_names=['text', 'label']
    )['train']

    # 数据集划分： 训练集0.8，验证集0.1，测试集0.1
    dataset_dict = dataset.train_test_split(test_size=0.2)
    dataset_dict['valid'], dataset_dict['test'] = dataset_dict['test'].train_test_split(test_size=0.5).values()
    print(dataset_dict)

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model)

    def map_func(batch):
        """batch映射函数：对text、label做tokenizer编码"""
        # 输入文本编码
        encoded = tokenizer(
            batch['text'],
            truncation=True,
            padding='max_length',
            max_length=64
        )
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']

        # label标签编码
        encoded = tokenizer(
            batch['label'],
            truncation=True,
            padding='max_length',
            max_length=64
        )
        labels = encoded['input_ids']

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

    # 批量map处理，删除原始text、label字段
    dataset_dict = dataset_dict.map(map_func, batched=True, remove_columns=['text', 'label'])

    # 磁盘保存huggingface dataset格式
    dataset_dict.save_to_disk(save_path)

if __name__ == '__main__':
    # 执行预处理
    process_data(
        config.PRE_TRAINED_DIR / 'bert-base-chinese',
        config.DATA_DIR / 'spell_check' / 'processed' / 'bert'
    )