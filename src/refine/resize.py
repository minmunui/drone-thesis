import argparse


def resize_image(img_path: str, reduction_ratio: int, target_path: str = None):
    """
    주어진 이미지 파일을 지정된 축소 비율로 크기를 조정하고, 결과를 지정된 경로에 저장합니다.
    
    Args:
        img_path (str): 원본 이미지 파일 경로
        reduction_ratio (int): 축소 비율 (예: 2는 절반 크기)
        target_path (str): 결과 이미지 저장 경로 (선택 사항)
    """
    from PIL import Image

    # 이미지 읽기
    image = Image.open(img_path)
    if image is None:
        print(f"오류: '{img_path}' 파일을 열 수 없습니다.")
        return

    # 이미지 크기 조정
    new_size = (image.width // reduction_ratio, image.height // reduction_ratio)
    resized_image = image.resize(new_size)
    # 결과 저장
    if target_path:
        dst_path = target_path
    else:
        dst_path = img_path.split('.')[0] + f'_resized_{reduction_ratio}.jpg'
    resized_image.save(dst_path)
    print(f"크기가 조정된 이미지가 '{dst_path}'(으)로 저장되었습니다.")
    

def main():
    parser = argparse.ArgumentParser(description="이미지 크기 조정 및 회전")
    parser.add_argument("img_path", type=str, help="원본 이미지 파일 경로")
    parser.add_argument("reduction_ratio", type=int, help="축소 비율 (예: 2는 절반 크기)")
    parser.add_argument("--target_path", type=str, help="결과 이미지 저장 경로 (선택 사항)")
    args = parser.parse_args()
    resize_image(args.img_path, args.reduction_ratio, args.target_path)
    
if __name__ == "__main__":
    main()