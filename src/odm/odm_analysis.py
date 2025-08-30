"""
OpenSFM 출력 데이터 로더 모듈

드론 이미지 처리를 위한 OpenSFM(Structure from Motion) 데이터를 
읽고 처리하는 함수들을 제공합니다.
"""

import os
import numpy as np
import gzip
import pickle
from typing import Dict, List, Any, Tuple
from ..coord import read_coord_from_file


def read_features_from_file(feature_path: str) -> np.ndarray:
    """
    특징점 파일에서 특징점 데이터를 로드합니다.

    Args:
        feature_path (str): 특징점 파일 경로
    
    Returns:
        np.ndarray: 로드된 특징점 배열 [x(-0.5 ~ 0.5), y(-0.3746 ~ 0.3746), ?, angle(-180, 180)]
    """
    with np.load(feature_path) as f:
        # 키값들: ['points', 'descriptors', 'colors', 'segmentations', 'instances', 'segmentation_labels', 'OPENSFM_FEATURES_VERSION']
        points = f['points']
        # points = [x(-0.5 ~ 0.5), y(-0.3746 ~ 0.3746), ?, angle(-180, 180)]
        return points


def read_matches_from_file(match_path: str) -> Dict[str, Any]:
    """
    매칭 파일에서 이미지 간 매칭 데이터를 로드합니다.

    Args:
        match_path (str): 매칭 파일 경로
    
    Returns:
        Dict: 매칭 데이터와 매칭 개수를 포함한 딕셔너리
    """
    with gzip.open(match_path, "rb") as f:
        data = pickle.load(f)
        return {
            "match": data,
            "num_matches": sum([len(list(v)) for v in data.values()])
        }


def get_data_directories(base_dir: str, data_name: str) -> Tuple[str, str, str, str]:
    """
    특징점, 매칭, 이미지 데이터의 디렉토리 경로를 반환합니다.

    Args:
        base_dir (str): 기본 디렉토리 경로
        data_name (str): 데이터셋 이름
    
    Returns:
        Tuple: (data_dir, feature_dir, match_dir, image_dir) 경로 튜플
    """
    data_dir = os.path.join(base_dir, data_name)
    feature_dir = os.path.join(data_dir, "opensfm/features")
    match_dir = os.path.join(data_dir, "opensfm/matches")
    image_dir = os.path.join(data_dir, "images")
    
    return data_dir, feature_dir, match_dir, image_dir


def load_dataset(base_dir: str, data_name: str) -> List[Dict[str, Any]]:
    """
    특징점, 매칭, GPS 좌표, 이미지 이름을 포함한 완전한 데이터셋을 로드합니다.

    Args:
        base_dir (str): 기본 디렉토리 경로
        data_name (str): 데이터셋 이름
    
    Returns:
        List[Dict]: feature, match, gps, name 데이터를 포함한 딕셔너리 리스트
    
    Raises:
        ValueError: 파일 개수가 일치하지 않을 때 발생
    """
    data_dir, feature_dir, match_dir, image_dir = get_data_directories(base_dir, data_name)
    
    # 파일 목록 가져오기 (정렬하여 순서 보장)
    feature_file_names = sorted(os.listdir(feature_dir))
    match_file_names = sorted(os.listdir(match_dir))
    image_file_names = sorted(os.listdir(image_dir))
    
    # 파일 개수 검증
    if not (len(feature_file_names) == len(match_file_names) == len(image_file_names)):
        raise ValueError(f"파일 개수 불일치: features={len(feature_file_names)}, "
                        f"matches={len(match_file_names)}, images={len(image_file_names)}")
    
    data = []
    for f_name, m_name, i_name in zip(feature_file_names, match_file_names, image_file_names):
        try:
            data.append({
                "feature": read_features_from_file(os.path.join(feature_dir, f_name)),
                "match": read_matches_from_file(os.path.join(match_dir, m_name)),
                "gps": read_coord_from_file(os.path.join(image_dir, i_name)),
                "name": i_name
            })
        except Exception as e:
            print(f"{i_name} 데이터 로딩 중 오류 발생: {e}")
            continue
    
    return data


def print_dataset_info(base_dir: str, data_name: str) -> None:
    """
    데이터셋 디렉토리에 대한 정보를 출력합니다.

    Args:
        base_dir (str): 기본 디렉토리 경로
        data_name (str): 데이터셋 이름
    """
    data_dir, feature_dir, match_dir, image_dir = get_data_directories(base_dir, data_name)
    
    print(f"데이터셋: {data_name}")
    print(f"데이터 디렉토리: {data_dir}")
    print(f"특징점 파일 개수: {len(os.listdir(feature_dir))}")
    print(f"매칭 파일 개수: {len(os.listdir(match_dir))}")
    print(f"이미지 파일 개수: {len(os.listdir(image_dir))}")
    print()
    print(f"특징점 디렉토리 내용: {os.listdir(feature_dir)[:5]}...")
    print(f"매칭 디렉토리 내용: {os.listdir(match_dir)[:5]}...")
    print(f"이미지 디렉토리 내용: {os.listdir(image_dir)[:5]}...")


def get_dataset_summary(data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    로드된 데이터셋의 요약 정보를 반환합니다.

    Args:
        data (List[Dict]): load_dataset()에서 반환된 데이터
    
    Returns:
        Dict: 데이터셋 요약 정보
    """
    if not data:
        return {"error": "데이터가 비어있습니다"}
    
    total_features = sum([len(item["feature"]) for item in data])
    total_matches = sum([item["match"]["num_matches"] for item in data])
    
    return {
        "총_이미지_수": len(data),
        "총_특징점_수": total_features,
        "총_매칭_수": total_matches,
        "평균_특징점_수": total_features / len(data),
        "평균_매칭_수": total_matches / len(data),
        "이미지_이름들": [item["name"] for item in data]
    }

def plot_odm_output(base_dir: str = None, data_name: str = None, data: List[Dict[str, Any]]= None):
    import matplotlib.pyplot as plt
    
    if not data:
        data = load_dataset(base_dir, data_name)

    if data:
        lats = [item["gps"][0] for item in data]
        lons = [item["gps"][1] for item in data]
        matches = [item["match"]["num_matches"] for item in data]
        names = [item["name"] for item in data]

        plt.figure(figsize=(12, 8))
    
    # 매칭 개수에 따라 색상을 다르게 하여 산점도 표시
    scatter = plt.scatter(lons, lats, c=matches, cmap='viridis', s=50, alpha=0.7, 
                         edgecolors='black', linewidth=0.5)
    
    # 컬러바 추가 (매칭 개수 표시)
    cbar = plt.colorbar(scatter, label='Number of Matches')
    
    plt.xlabel('Longitude', fontsize=12)
    plt.ylabel('Latitude', fontsize=12)
    plt.title(f'{data_name} Dataset - Drone Image Capture Locations (Colored by Match Count)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # 축 비율 조정 (위도/경도 비율 고려)
    plt.axis('equal')
    
    plt.tight_layout()
    plt.show()