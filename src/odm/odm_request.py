from argparse import ArgumentParser
from re import A
from click import Argument
import requests
import json
import os

url = "http://127.0.0.1:3000"

options_data = [
    # {"name": "skip-3dmodel", "value": True},
    {"name": "fast-orthophoto", "value": True},
    {"name": "orthophoto-png", "value": True}
]

def is_image_file(filename: str) -> bool:
    return filename.lower().endswith((".jpg", ".png", ".tif", "jpeg", ".gif"))

def send_odm_request(image_dir : str, image_names : list[str], req_name:str):
    
    if image_names is None:
        image_names = os.listdir(image_dir)

    payload = {
        'name' : (None, req_name),
        'webhook' : (None, ""),
        'skipPostProcessing' : (None, 'true'),
        'options': (None, json.dumps(options_data))
    }
    
    print(f"프로젝트 초기화")
    init_response = requests.post(f"{url}/task/new/init?token=", files=payload)
    uuid = init_response.json().get("uuid")

    try: 
        print(f"응답: {uuid}")
    except Exception as e:
        print(f"오류 발생: {e}")

    for image in image_names:
        if is_image_file(image):
            print(f"전송 중 : {image}")
            with open(os.path.join(image_dir, image), "rb") as img_file:
                files = {
                    'images': img_file
                }
                response = requests.post(f"{url}/task/new/upload/{uuid}?token=", files=files)
                print(f"업로드 응답 {image}: {response.json()}")
                
    print(f"수행요청")

    commit_response = requests.post(f"{url}/task/new/commit/{uuid}?token=")
    print(f"커밋 응답: {commit_response.json()}")
    
    return uuid

if __name__ == "__main__":
    arg_parser = ArgumentParser()
    arg_parser.add_argument("images", nargs="?", default="path/to/your/images")
    arg_parser.add_argument("name", nargs="?", default="your_project_name")
    args = arg_parser.parse_args()
    send_odm_request(args.images, args.name)