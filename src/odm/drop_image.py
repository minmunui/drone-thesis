import os
from src.odm.odm_analysis import load_dataset, plot_odm_output
from typing import Any
import numpy as np

from src.odm.odm_request import send_odm_request

def drop_random_image(data: list[dict[str, Any]], num_drop: int) -> list[dict[str, Any]]:
    """
    데이터에서 특정 개수의 이미지를 무작위로 제거합니다. 

    Args:
        data (list[dict[str, Any]]): 이미지 데이터 리스트
        num_drop (int): 제거할 이미지 개수

    Returns:
        list[dict[str, Any]]: 무작위로 선택된 이미지를 제거한 데이터 리스트
    """
    if not data:
        return data

    # 무작위로 이미지 인덱스 선택
    drop_indices = np.random.choice(len(data), size=num_drop, replace=False)
    return [item for i, item in enumerate(data) if i not in drop_indices]

def drop_image(data: list[dict[str, Any]], num_drop:int, recursive_match: bool = False) -> list[dict[str, Any]]:
    """
    데이터에서 가장 높은 Match를 가진 Top N 이미지를 제거합니다.

    Args:
        data (list[dict[str, Any]]): 이미지 데이터 리스트
        num_drop (int): 제거할 이미지 개수

    Returns:
        list[dict[str, Any]]: 제거된 이미지를 제외한 데이터 리스트
    """
    if not data:
        return data

    # Match 점수를 기준으로 정렬
    if recursive_match:
        for i in range(num_drop):
            sorted_data = sorted(data, key=lambda x: x["match"].get("num_matches", 0), reverse=True)
            # 최고 매칭 이미지의 데이터
            dropped_image = sorted_data[0]
            print(f"Removing image: {dropped_image['name']}, num_match = {dropped_image['match'].get('num_matches', 0)}")
            # 최고 매칭 이미지를 데이터에서 제거
            sorted_data = sorted_data[1:]
            # 최고 매칭 이미지와 관련된 매칭 정보도 제거
            for _matched_image_name, _matches in dropped_image["match"].get("match", {}).items():
                for _data in sorted_data:
                    # 삭제할 데이터와 match가 있는 모든 데이터에서 dropped_image의 match 정보 제거
                    if _data["name"] == _matched_image_name:
                        print(f"Removing related match: {dropped_image['name']}-{_matched_image_name}, num_match = {_data['match']['num_matches']} - {len(_matches)}")
                        _data["match"]["num_matches"] -= len(_matches)
                        _data["match"]["match"].pop(_matched_image_name, None)
        return sorted_data
    else:
        sorted_data = sorted(data, key=lambda x: x["match"].get("num_matches", 0), reverse=True)
        # 상위 N개의 이미지 제거
        return sorted_data[num_drop:]

def drop_and_odm(base_dir:str, data_name:str, drop_proportion:list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], recursive_match = False):
    
    data = load_dataset(base_dir, data_name)
    print(f"Original data: {len(data)}")

    plot_odm_output(data=data, data_name=f"{data_name}_original")

    data_path = os.path.join(base_dir, data_name, "images")

    for p_drop in drop_proportion:
        n_drop = int(len(data) * p_drop)
        dropped_data = drop_image(data, n_drop, recursive_match=recursive_match)

        plot_odm_output(data=dropped_data, data_name=f"{data_name}_drop_{int(p_drop * 100)}%")

        print(f"{len(data)} -> {len(dropped_data)}")
        send_odm_request(image_dir=data_path, image_names=[item["name"] for item in dropped_data], req_name=f"{data_name}_drop_{int(p_drop * 100)}%")
        print(f"Sent request for {len(dropped_data)} images with {int(p_drop * 100)}% drop")

        
