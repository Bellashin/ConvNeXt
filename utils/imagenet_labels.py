import json

def load_class_mapping(class_to_idx, config):
    labels_path = f"{config['data_root']}/Labels.json"

    with open(labels_path, 'r') as f:
        wordnet_to_name = json.load(f)

    idx_to_name ={
        idx: wordnet_to_name.get(wordnet_id, wordnet_id)
        for wordnet_id, idx in class_to_idx.items()
    }

    return idx_to_name