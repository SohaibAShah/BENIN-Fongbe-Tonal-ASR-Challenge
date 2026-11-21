from huggingface_hub import HfApi, list_repo_files

try:
    api = HfApi()
    repo_id = "JaimeMaLangue-Zindi/JML-Hackathon-fon-asr-data"
    info = api.repo_info(repo_id, repo_type="dataset")
    print(f"✅ Repo accessible: {info.id} (Private: {info.private})")
    files = list_repo_files(repo_id, repo_type="dataset")
    print(f"Total files in repo: {len(files)}")
    print("Files snippet:")
    for f in files[:20]:
        print(" -", f)
except Exception as e:
    print(f"❌ Error accessing HF repo: {e}")
