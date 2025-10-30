"""
OpenSFM 출력 데이터 로더 모듈

드론 이미지 처리를 위한 OpenSFM(Structure from Motion) 데이터를 
읽고 처리하는 함수들을 제공합니다.
"""

import os
import numpy as np
import gzip
import pickle
from typing import Dict, List, Any, Tuple, TypedDict
from ..coord import read_coord_from_file


class ImageData(TypedDict):
    """이미지 데이터를 담는 타입 정의"""
    feature: np.ndarray
    match: Dict[str, Any]  # 매칭 데이터 원본 (이미지명 -> 매칭 인덱스 배열)
    gps: Tuple[float, float, float]
    num_match: int  # 총 매칭 개수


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
        Dict: 매칭 데이터 원본
    """
    with gzip.open(match_path, "rb") as f:
        data = pickle.load(f)
        return data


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


def load_dataset(base_dir: str, data_name: str, integrate_matches: bool = True) -> Dict[str, ImageData]:
    """
    특징점, 매칭, GPS 좌표, 이미지 이름을 포함한 완전한 데이터셋을 로드합니다.

    Args:
        base_dir (str): 기본 디렉토리 경로
        data_name (str): 데이터셋 이름
        integrate_matches (bool): 양방향 매칭 정보 통합 여부 (기본값: True)
    
    Returns:
        Dict[str, Dict]: 이미지 이름을 키로 하고 feature, match, gps 데이터를 포함한 딕셔너리
    
    Raises:
        ValueError: 파일 개수가 일치하지 않을 때 발생
    """
    data_dir, feature_dir, match_dir, image_dir = get_data_directories(base_dir, data_name)
    
    # 파일 목록 가져오기 (정렬하여 순서 보장)
    feature_file_names = sorted(os.listdir(feature_dir))
    match_file_names = sorted(os.listdir(match_dir))
    image_file_names = sorted(os.listdir(image_dir))
    
    image_file_names = [f for f in image_file_names if "resized" not in f] # 'resized'가 포함된 파일명 제외
    
    # 파일 개수 검증
    if not (len(feature_file_names) == len(match_file_names) == len(image_file_names)):
        raise ValueError(f"파일 개수 불일치: features={len(feature_file_names)}, "
                        f"matches={len(match_file_names)}, images={len(image_file_names)}")
    
    data = {}
    for f_name, m_name, i_name in zip(feature_file_names, match_file_names, image_file_names):
        try:
            match = read_matches_from_file(os.path.join(match_dir, m_name))
            
            data[i_name] = {
                "feature": read_features_from_file(os.path.join(feature_dir, f_name)),
                "match": match,
                "gps": read_coord_from_file(os.path.join(image_dir, i_name)),
                "num_match": sum([len(list(v)) for v in match.values()])
            }
        except Exception as e:
            print(f"{i_name} 데이터 로딩 중 오류 발생:")
            print(f"  - 오류 타입: {type(e).__name__}")
            print(f"  - 오류 메시지: {str(e)}")
            print(f"  - Feature 파일: {f_name}")
            print(f"  - Match 파일: {m_name}")
            print(f"  - Image 파일: {i_name}")
            continue
    
    # 모든 데이터 로딩 후 매칭 정보 양방향 통합
    if integrate_matches:
        print("매칭 정보를 양방향으로 통합 중...")
        for i_name, item_data in data.items():
            try:
                for matched_image_name, matches in item_data["match"].items():
                    if matched_image_name in data:
                        # 이미 해당 방향의 매칭이 있는지 확인
                        if i_name not in data[matched_image_name]["match"]:
                            # 양방향 매칭 정보 통합
                            data[matched_image_name]["match"][i_name] = matches
                            data[matched_image_name]["num_match"] += len(matches)
                            print(f"  추가된 양방향 매칭: {matched_image_name} <- {i_name} ({len(matches)} matches)")
            except Exception as e:
                print(f"{i_name} 매칭 정보 통합 중 오류: {type(e).__name__}: {e}")
                continue
        print(f"양방향 매칭 통합 완료. 총 {len(data)}개 이미지 처리됨.")
    else:
        print("양방향 매칭 통합을 건너뜁니다.")
    
    return data


def integrate_bidirectional_matches(data: Dict[str, ImageData]) -> Dict[str, ImageData]:
    """
    매칭 정보를 양방향으로 통합합니다. (선택적 사용)
    
    Args:
        data (Dict[str, ImageData]): 로드된 데이터셋
    
    Returns:
        Dict[str, ImageData]: 양방향 매칭이 통합된 데이터셋
    """
    integrated_data = data.copy()
    
    for i_name, item_data in integrated_data.items():
        try:
            for matched_image_name, matches in item_data["match"].items():
                if matched_image_name in integrated_data:
                    # 양방향 매칭 정보 통합
                    if i_name not in integrated_data[matched_image_name]["match"]:
                        integrated_data[matched_image_name]["match"][i_name] = matches
                        integrated_data[matched_image_name]["num_match"] += len(matches)
        except Exception as e:
            print(f"{i_name} 매칭 정보 통합 중 오류: {e}")
            continue
    
    return integrated_data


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


def get_dataset_summary(data: Dict[str, ImageData]) -> Dict[str, Any]:
    """
    로드된 데이터셋의 요약 정보를 반환합니다.

    Args:
        data (Dict[str, ImageData]): load_dataset()에서 반환된 데이터
    
    Returns:
        Dict: 데이터셋 요약 정보
    """
    if not data:
        return {"error": "데이터가 비어있습니다"}
    
    total_features = sum([len(item["feature"]) for item in data.values()])
    total_matches = sum([item["num_match"] for item in data.values()])
    
    return {
        "총_이미지_수": len(data),
        "총_특징점_수": total_features,
        "총_매칭_수": total_matches,
        "평균_특징점_수": total_features / len(data),
        "평균_매칭_수": total_matches / len(data),
        "이미지_이름들": list(data.keys())
    }

def plot_odm_output(base_dir: str = None, data_name: str = None, data: Dict[str, ImageData] = None):
    import matplotlib.pyplot as plt
    
    if not data:
        data = load_dataset(base_dir, data_name)

    if data:
        lats = [item["gps"][0] for item in data.values()]
        lons = [item["gps"][1] for item in data.values()]
        matches = [item["num_match"] for item in data.values()]
        names = list(data.keys())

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