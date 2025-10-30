"""
드론 이미지 처리를 위한 설정 파일

OpenSFM 데이터 처리에 필요한 기본 설정값들을 정의합니다.
"""

import os

# 기본 데이터 디렉토리
DEFAULT_BASE_DIR = "../data/output_raw"
DEFAULT_OUTPUT_DIR = "../data/processed"

# OpenSFM 디렉토리 구조
OPENSFM_FEATURES_DIR = "opensfm/features"
OPENSFM_MATCHES_DIR = "opensfm/matches"
IMAGES_DIR = "images"

# 파일 확장자
FEATURE_FILE_EXT = ".npz"
MATCH_FILE_EXT = ".pkl.gz"
IMAGE_FILE_EXTS = [".jpg", ".jpeg", ".png", ".tiff", ".tif"]

# 좌표 시스템
DEFAULT_CRS = "EPSG:4326"  # WGS84

# 처리 옵션
VERBOSE = True
MAX_WORKERS = 4  # 병렬 처리를 위한 최대 워커 수
