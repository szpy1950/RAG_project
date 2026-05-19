# downloads a few famous machine learning papers from arxiv as pdf

import os
import requests


# where to save the pdf files
DATA_DIR = "data"

# arxiv paper ids with friendly file names
PAPERS = {
    "attention_is_all_you_need": "1706.03762",
    "bert": "1810.04805",
    "rag": "2005.11401",
    "llama": "2302.13971",
    "instructgpt": "2203.02155",
}


def download_paper(name, arxiv_id):
    # save to data/<name>.pdf, skip if already there
    path = os.path.join(DATA_DIR, f"{name}.pdf")
    if os.path.exists(path):
        print(f"skip {name}, already downloaded")
        return

    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    print(f"downloading {name}")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    with open(path, "wb") as f:
        f.write(response.content)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, arxiv_id in PAPERS.items():
        download_paper(name, arxiv_id)
    print("done")


if __name__ == "__main__":
    main()
