import hashlib
import os

def get_dir_hash(directory):
    hasher = hashlib.md5()
    for root, _, files in os.walk(directory):
        for names in sorted(files):
            filepath = os.path.join(root, names)
            with open(filepath, 'rb') as f:
                while True:
                    data = f.read(65536)
                    if not data: break
                    hasher.update(data)
    return hasher.hexdigest()
