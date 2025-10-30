import copy
import os
import time
from typing import Any, Dict
import cv2
import numpy as np
from PIL import Image
from src.odm.odm_analysis import load_dataset, plot_odm_output, ImageData

from src.odm.odm_request import send_odm_request


def resize_image_with_exif(original_path: str, new_path: str, scale_factor: float = 0.5, debug: bool = True) -> bool:
    """
    이미지를 리사이즈하면서 EXIF 정보를 보존합니다.
    
    Args:
        original_path (str): 원본 이미지 경로
        new_path (str): 저장할 리사이즈된 이미지 경로
        scale_factor (float): 크기 조정 비율 (기본값: 0.5 = 50% 축소)
        debug (bool): 디버깅 정보 출력 여부
    
    Returns:
        bool: 성공 여부 (True: 성공, False: 실패)
    """
    try:
        # PIL을 사용하여 이미지와 EXIF 정보 로드
        with Image.open(original_path) as img:
            # 이미지 리사이즈
            new_size = (int(img.width * scale_factor), int(img.height * scale_factor))
            resized_img = img.resize(new_size, Image.LANCZOS)
            
            # EXIF 정보가 있으면 보존하여 저장
            if 'exif' in img.info:
                resized_img.save(new_path, exif=img.info['exif'])
            else:
                resized_img.save(new_path)
                
        if debug:
            print(f"  이미지 리사이즈 완료: {os.path.basename(new_path)} (EXIF 보존)")
        return True
        
    except Exception as e:
        if debug:
            print(f"  EXIF 보존 실패, OpenCV로 대체: {e}")
        
        try:
            # fallback: OpenCV 사용 (EXIF 정보는 손실됨)
            image_to_resize = cv2.imread(original_path)
            if image_to_resize is None:
                if debug:
                    print(f"  이미지 로드 실패: {original_path}")
                return False
                
            cv2.imwrite(
                new_path,
                cv2.resize(
                    src=image_to_resize,
                    dsize=(
                        int(image_to_resize.shape[1] * scale_factor),
                        int(image_to_resize.shape[0] * scale_factor),
                    ),
                ),
            )
            
            if debug:
                print(f"  이미지 리사이즈 완료: {os.path.basename(new_path)} (OpenCV, EXIF 손실)")
            return True
            
        except Exception as opencv_e:
            if debug:
                print(f"  OpenCV 리사이즈도 실패: {opencv_e}")
            return False


def drop_random_image(
    data: Dict[str, ImageData], num_drop: int
) -> Dict[str, ImageData]:
    """
    데이터에서 특정 개수의 이미지를 무작위로 제거합니다.

    Args:
        data (Dict[str, ImageData]): 이미지 데이터 딕셔너리 (이미지명을 키로 사용)
        num_drop (int): 제거할 이미지 개수

    Returns:
        Dict[str, ImageData]: 무작위로 선택된 이미지를 제거한 데이터 딕셔너리
    """
    if not data:
        return data

    # 무작위로 이미지 이름 선택
    image_names = list(data.keys())
    drop_names = np.random.choice(image_names, size=num_drop, replace=False)
    return {name: item for name, item in data.items() if name not in drop_names}


def drop_image(
    data: Dict[str, ImageData],
    num_drop: int,
    recursive_match: bool = False,
    descending: bool = True,
    debug: bool = True,
) -> Dict[str, ImageData]:
    """
    데이터에서 가장 높은 Match를 가진 Top N 이미지를 제거합니다.

    Args:
        data (Dict[str, ImageData]): 이미지 데이터 딕셔너리 (이미지명을 키로 사용)
        num_drop (int): 제거할 이미지 개수
        recursive_match (bool): 재귀적으로 매칭 정보를 업데이트할지 여부
        descending (bool): Match 점수를 기준으로 내림차순 정렬할지 여부. True일 경우 Match점수가 높은 것부터 제거함 (기본값: True)
        debug (bool): 디버깅 정보 출력 여부

    Returns:
        Dict[str, ImageData]: 제거된 이미지를 제외한 데이터 딕셔너리
    """
    if debug:
        print(f"=== drop_image 시작 ===")
        print(f"입력 데이터 개수: {len(data)}")
        print(f"제거할 개수: {num_drop}")
        print(f"재귀 모드: {recursive_match}")
        print(f"초기 매칭 점수 상위 5개:")
        sorted_initial = sorted(
            data.items(), key=lambda x: x[1]["num_match"], reverse=descending
        )[:5]
        for name, img_data in sorted_initial:
            print(f"  {name}: {img_data['num_match']} matches")
        print()

    if not data:
        if debug:
            print("데이터가 비어있음, 원본 반환")
        return data

    # 딕셔너리를 복사하여 원본 데이터 보존
    working_data = copy.deepcopy(data)

    if recursive_match:
        if debug:
            print("=== 재귀 모드 시작 ===")

        dropped_images = []  # 제거된 이미지 추적

        for i in range(num_drop):
            if debug:
                print(f"\n--- Round {i+1} ---")
                print(f"현재 남은 이미지 개수: {len(working_data)}")

            # Match 점수를 기준으로 정렬
            sorted_items = sorted(
                working_data.items(),
                key=lambda x: x[1]["num_match"],
                reverse=descending,
            )

            if not sorted_items or sorted_items[0][1]["num_match"] == 0:
                if debug:
                    print("더 이상 제거할 이미지가 없음")
                break

            # 최고/최저 매칭 이미지
            dropped_name, dropped_data = sorted_items[0]
            dropped_images.append(dropped_name)

            if debug:
                print(f"제거할 이미지: {dropped_name}")
                print(f"  - num_match: {dropped_data['num_match']}")
                print(f"  - 연결된 이미지 수: {len(dropped_data['match'])}")
                print(f"  - 연결된 이미지들: {list(dropped_data['match'].keys())}")

            # 최고/최저 매칭 이미지를 데이터에서 제거
            del working_data[dropped_name]

            # 최고/최저 매칭 이미지와 관련된 매칭 정보도 제거
            updated_images = []
            for matched_image_name, matches in dropped_data["match"].items():
                if matched_image_name in working_data:
                    old_count = working_data[matched_image_name]["num_match"]
                    working_data[matched_image_name]["num_match"] -= len(matches)
                    new_count = working_data[matched_image_name]["num_match"]
                    updated_images.append(
                        (matched_image_name, old_count, new_count, len(matches))
                    )

                    if dropped_name in working_data[matched_image_name]["match"]:
                        del working_data[matched_image_name]["match"][dropped_name]

            if debug and updated_images:
                print(f"  업데이트된 이미지들:")
                for img_name, old_count, new_count, removed_matches in updated_images:
                    print(
                        f"    {img_name}: {old_count} -> {new_count} (-{removed_matches})"
                    )

        if debug:
            print(f"\n=== 재귀 모드 완료 ===")
            print(f"제거된 이미지들: {dropped_images}")
            print(f"최종 남은 이미지 개수: {len(working_data)}")

        return working_data
    else:
        if debug:
            print("=== 단순 제거 모드 ===")

        # Match 점수를 기준으로 정렬하고 상위 N개 제거
        sorted_items = sorted(
            working_data.items(), key=lambda x: x[1]["num_match"], reverse=descending
        )

        if debug:
            print(f"제거될 상위 {num_drop}개 이미지:")
            for i, (name, img_data) in enumerate(sorted_items[:num_drop]):
                print(f"  {i+1}. {name}: {img_data['num_match']} matches")

        # 상위 N개의 이미지 제거
        remaining_items = sorted_items[num_drop:]

        if debug:
            print(f"최종 남은 이미지 개수: {len(remaining_items)}")

        return dict(remaining_items)


def resize_image(
    data: Dict[str, ImageData],
    num_resize: float,
    image_path: str,
    recursive_match: bool = True,
    descending: bool = True,
    debug: bool = True,
) -> tuple[Dict[str, ImageData], Dict[str, Any]]:
    if debug:
        print(f"=== drop_image 시작 ===")
        print(f"입력 데이터 개수: {len(data)}")
        print(f"제거할 개수: {num_resize}")
        print(f"재귀 모드: {recursive_match}")
        print(f"초기 매칭 점수 상위 5개:")
        sorted_initial = sorted(
            data.items(), key=lambda x: x[1]["num_match"], reverse=descending
        )[:5]
        for name, img_data in sorted_initial:
            print(f"  {name}: {img_data['num_match']} matches")
        print()

    if not data:
        if debug:
            print("데이터가 비어있음, 원본 반환")
        return data

    # 딕셔너리를 복사하여 원본 데이터 보존
    working_data = copy.deepcopy(data)

    if recursive_match:
        if debug:
            print("=== 재귀 모드 시작 ===")

        dropped_images = []  # 제거된 이미지 추적
        resized_images = {}  # 크기 조정된 이미지 추적

        for i in range(num_resize):
            if debug:
                print(f"\n--- Round {i+1} ---")
                print(f"현재 남은 이미지 개수: {len(working_data)}")

            # Match 점수를 기준으로 정렬
            sorted_items = sorted(
                working_data.items(),
                key=lambda x: x[1]["num_match"],
                reverse=descending,
            )

            if not sorted_items or sorted_items[0][1]["num_match"] == 0:
                if debug:
                    print("더 이상 제거할 이미지가 없음")
                break

            # 최고/최저 매칭 이미지
            resized_image, dropped_data = sorted_items[0]
            dropped_images.append(resized_image)

            if debug:
                print(f"제거할 이미지: {resized_image}")
                print(f"  - num_match: {dropped_data['num_match']}")
                print(f"  - 연결된 이미지 수: {len(dropped_data['match'])}")
                print(f"  - 연결된 이미지들: {list(dropped_data['match'].keys())}")

            # 이미지를 리사이즈하여 'resized_' 접두사를 붙임
            new_image_name = f"resized_{resized_image}"
            
            resized_images[new_image_name] = {}
            # 이미지 크기 조정 로직 - EXIF 정보 보존
            original_path = os.path.join(image_path, resized_image)
            new_path = os.path.join(image_path, new_image_name)
            
            # 리팩토링된 함수 사용
            resize_success = resize_image_with_exif(original_path, new_path, scale_factor=0.5, debug=debug)
            
            if not resize_success:
                if debug:
                    print(f"  이미지 리사이즈 실패: {resized_image}")
                continue  # 실패한 경우 다음 라운드로 건너뛰기

            # 최고/최저 매칭 이미지를 데이터에서 제거
            del working_data[resized_image]

            # 최고/최저 매칭 이미지와 관련된 매칭 정보도 제거
            updated_images = []
            for matched_image_name, matches in dropped_data["match"].items():
                if matched_image_name in working_data:
                    old_count = working_data[matched_image_name]["num_match"]
                    working_data[matched_image_name]["num_match"] -= len(matches)
                    new_count = working_data[matched_image_name]["num_match"]
                    updated_images.append(
                        (matched_image_name, old_count, new_count, len(matches))
                    )

                    if resized_image in working_data[matched_image_name]["match"]:
                        del working_data[matched_image_name]["match"][resized_image]

            if debug and updated_images:
                print(f"  업데이트된 이미지들:")
                for img_name, old_count, new_count, removed_matches in updated_images:
                    print(
                        f"    {img_name}: {old_count} -> {new_count} (-{removed_matches})"
                    )

        if debug:
            print(f"\n=== 재귀 모드 완료 ===")
            print(f"제거된 이미지들: {dropped_images}")
            print(f"최종 남은 이미지 개수: {len(working_data)}")

        return working_data, resized_images
    else:
        if debug:
            print("=== 단순 제거 모드 ===")

        # Match 점수를 기준으로 정렬하고 상위 N개 제거
        sorted_items = sorted(
            working_data.items(), key=lambda x: x[1]["num_match"], reverse=descending
        )

        if debug:
            print(f"제거될 상위 {num_resize}개 이미지:")
            for i, (name, img_data) in enumerate(sorted_items[:num_resize]):
                print(f"  {i+1}. {name}: {img_data['num_match']} matches")

        # 상위 N개의 이미지 제거
        remaining_items = sorted_items[num_resize:]

        if debug:
            print(f"최종 남은 이미지 개수: {len(remaining_items)}")

        return dict(remaining_items), dict(sorted_items[:num_resize])


def drop_and_odm(
    base_dir: str,
    data_name: str,
    drop_proportion: list[float] = [0.5, 0.66666, 0.75, 0.8, 0.88888, 0.9],
    recursive_match: bool = True,
    descending: bool = True,
    integrate_matches: bool = True,
):

    data = load_dataset(base_dir, data_name, integrate_matches=integrate_matches)
    print(f"Original data: {len(data)}")

    plot_odm_output(data=data, data_name=f"{data_name}_original")

    data_path = os.path.join(base_dir, data_name, "images")

    for p_drop in drop_proportion:
        n_drop = int(len(data) * p_drop)
        current_data = drop_image(
            data, n_drop, recursive_match=recursive_match, descending=descending
        )

        plot_odm_output(
            data=current_data, data_name=f"{data_name}_drop_{p_drop * 100:.4f}%{'' if descending else "_asc"}"
        )

        print(f"{len(data)} -> {len(current_data)}")
        # 딕셔너리에서 이미지 이름 리스트 추출
        send_odm_request(
            image_dir=data_path,
            image_names=list(current_data.keys()),
            req_name=f"{data_name}_drop_{p_drop * 100:.4f}%{'' if descending else "_asc"}",
        )
        print(
            f"Sent request for {len(current_data)} images with {p_drop * 100:.4f}% drop"
        )
        time.sleep(60)

def interval_drop_and_odm(
    base_dir: str,
    data_name: str,
    drop_intervals: list[int] = [2, 3, 4, 5, 9, 10]
):
    image_names = os.listdir(os.path.join(base_dir, data_name, "images"))
    image_names = [name for name in image_names if "resized" not in name]
    print(f"Original data: {len(image_names)}")
    
    
    for interval in drop_intervals:
        remaining_image_names = image_names[::interval]
        send_odm_request(
            image_dir=os.path.join(base_dir, data_name, "images"),
            image_names=remaining_image_names,
            req_name=f"{data_name}_interval_drop_{100-1.0/interval * 100:.4f}",
        )

def resize_and_odm(
    base_dir: str,
    data_name: str,
    resize_proportion: list[float] = [0.5, 0.6666, 0.75, 0.8, 0.88888, 0.9],
    recursive_match: bool = True,
    integrate_matches: bool = True,
    descending: bool = True,
):

    data = load_dataset(base_dir, data_name, integrate_matches=integrate_matches)
    print(f"Original data: {len(data)}")

    plot_odm_output(data=data, data_name=f"{data_name}_original")

    data_path = os.path.join(base_dir, data_name, "images")

    for p_drop in resize_proportion:
        n_drop = int(len(data) * p_drop)
        print(f"resize_image(data, {n_drop}, recursive_match={recursive_match}, descending={descending}, image_path={data_path})")
        current_data, resized_data = resize_image(data, n_drop, recursive_match=recursive_match, image_path=data_path, descending=descending, debug=True)

        plot_odm_output(
            data=current_data, data_name=f"{data_name}_resize_{p_drop * 100:.4f}%"
        )

        # 딕셔너리에서 이미지 이름 리스트 추출
        image_names = list(current_data.keys()) + list(resized_data.keys())
        
        send_odm_request(
            image_dir=data_path,
            image_names=image_names,
            req_name=f"{data_name}_resize_{p_drop * 100:.4f}%{'' if descending else '_asc'}",
        )
        print(
            f"Sent request for {len(current_data)} images with {p_drop * 100:.4f}% drop"
        )
        time.sleep(60)


def interval_resize_and_odm(
    base_dir: str,
    data_name: str,
    resize_intervals: list[int] = [2, 3, 4, 5, 9, 10]
):
    image_names = os.listdir(os.path.join(base_dir, data_name, "images"))
    image_names = [name for name in image_names if "resized" not in name]
    print(f"Original data: {len(image_names)}")
    
    
    for interval in resize_intervals:
        raw_image_names = image_names[::interval]
        image_names_to_resize = [name for name in image_names if name not in raw_image_names]
        resized_image_names = [f"resized_{name}" for name in image_names_to_resize]
        for image_name_to_resize in image_names_to_resize:
            resize_image_with_exif(
                original_path=os.path.join(base_dir, data_name, "images", image_name_to_resize),
                new_path=os.path.join(base_dir, data_name, "images", f"resized_{image_name_to_resize}"),
                scale_factor=0.5,
                debug=True
            )
        send_odm_request(
            image_dir=os.path.join(base_dir, data_name, "images"),
            image_names=resized_image_names + raw_image_names,
            req_name=f"{data_name}_interval_resize_{100-1.0/interval * 100:.4f}",
        )