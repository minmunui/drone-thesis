#!/usr/bin/env python3
"""
드론 이미지 처리 환경 설정 스크립트
다른 컴퓨터에서 즉시 실행할 수 있도록 필요한 모든 것을 설치합니다.
"""

import os
import sys
import subprocess
import urllib.request
import hashlib
from pathlib import Path

def run_cmd(cmd, description=""):
    """명령어 실행"""
    print(f"\n🔄 {description}")
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Error: {result.stderr}")
        return False
    print(f"✅ Success: {description}")
    return True

def download_file(url, filepath, expected_hash=None):
    """파일 다운로드 및 해시 검증"""
    if os.path.exists(filepath):
        print(f"✅ {filepath} already exists")
        return True
    
    print(f"📥 Downloading {url}")
    try:
        urllib.request.urlretrieve(url, filepath)
        
        if expected_hash:
            with open(filepath, 'rb') as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()[:16]
                if expected_hash[:16] != file_hash:
                    print(f"❌ Hash mismatch for {filepath}")
                    os.remove(filepath)
                    return False
        
        print(f"✅ Downloaded {filepath}")
        return True
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False

def main():
    print("🚀 드론 이미지 처리 환경 설정을 시작합니다...")
    
    # 0. 시스템 체크
    print(f"Python version: {sys.version}")
    print(f"Current directory: {os.getcwd()}")
    
    # 1. pip 업그레이드
    if not run_cmd("python -m pip install --upgrade pip", "Upgrading pip"):
        print("⚠️  pip upgrade failed, continuing...")
    
    # 2. Python 패키지 설치
    packages = [
        "torch",
        "torchvision", 
        "opencv-python",
        "matplotlib",
        "numpy",
        "pillow",
        "ftfy",
        "regex",
        "tqdm"
    ]
    
    for package in packages:
        if not run_cmd(f"python -m pip install {package}", f"Installing {package}"):
            print(f"❌ Failed to install {package}")
            return False
    
    # 3. CLIP 설치
    if not run_cmd("python -m pip install git+https://github.com/openai/CLIP.git", "Installing CLIP"):
        print("❌ Failed to install CLIP")
        return False
    
    # 4. Segment Anything 설치
    if not run_cmd("python -m pip install git+https://github.com/facebookresearch/segment-anything.git", "Installing Segment Anything"):
        print("❌ Failed to install Segment Anything")
        return False
    
    # 5. 디렉토리 생성
    dirs = [
        "models", 
        "data/results/buildings",
        "data/DJI_202507211557_011_hwangsan90",
        "src"
    ]
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {dir_path}")
    
    # 6. SAM 모델 다운로드
    sam_models = [
        {
            "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
            "path": "models/sam_vit_b_01ec64.pth",
            "description": "SAM ViT-B model (효율적, 필수)"
        },
        {
            "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
            "path": "models/sam_vit_h_4b8939.pth",
            "description": "SAM ViT-H model (고성능, 선택적)"
        }
    ]
    
    print("\n📦 SAM 모델을 다운로드합니다...")
    for i, model in enumerate(sam_models):
        print(f"\n⬇️  {model['description']}")
        success = download_file(model["url"], model["path"])
        
        # ViT-B 모델은 필수, ViT-H 모델은 선택적
        if not success:
            if "vit_b" in model["path"].lower():
                print(f"❌ Failed to download {model['path']} - 필수 모델이므로 설정 중단")
                return False
            else:
                print(f"⚠️  Failed to download {model['path']} - 선택적 모델이므로 계속 진행")
                print("    (VRAM이 충분한 경우에만 ViT-H 모델이 필요합니다)")
    
    # 7. src 폴더 확인 및 sam.py 체크
    if not os.path.exists("src/sam.py"):
        print("⚠️  src/sam.py 파일이 없습니다. 메인 코드를 복사해주세요.")
    
    # 8. 테스트 이미지 준비 안내
    print("\n📸 사용 방법:")
    print("1. 드론 이미지를 data/DJI_202507211557_011_hwangsan90/ 폴더에 복사")
    print("2. 또는 src/sam.py에서 input_directory 경로를 수정")
    print("3. python src/sam.py 실행")
    
    # 9. 실행 스크립트 생성
    run_script = """#!/bin/bash
# 드론 이미지 처리 실행 스크립트

echo "🚀 드론 이미지 건물 세그먼테이션을 시작합니다..."

# 환경 체크
python -c "
import torch
import sys
print(f'Python: {sys.version}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB')
else:
    print('CPU 모드로 실행됩니다')
"

# 메인 스크립트 실행
python src/sam.py

echo "✅ 완료! data/results/buildings/ 폴더에서 결과를 확인하세요."
"""
    
    with open("run.sh", "w") as f:
        f.write(run_script)
    os.chmod("run.sh", 0o755)
    
    print("\n🎉 설정이 완료되었습니다!")
    print("\n📋 실행 방법:")
    print("1. 드론 이미지를 data/DJI_202507211557_011_hwangsan90/ 폴더에 복사")
    print("2. ./run.sh 실행 또는 python src/sam.py 직접 실행")
    print("3. data/results/buildings/ 폴더에서 결과 확인")
    
    print("\n💡 참고사항:")
    print("- 이미지는 원본 크기 그대로 처리됩니다")
    print("- GPU/CPU 자동 감지 및 사용")
    print("- 메모리 부족 시 자동으로 배치 크기 조정")
    
    return True

if __name__ == "__main__":
    if main():
        print("\n✅ 설정 성공!")
        sys.exit(0)
    else:
        print("\n❌ 설정 실패!")
        sys.exit(1)
