import pathlib
import cv2
import numpy as np
import kornia.utils
import torch.utils.data
from PIL import Image


# from CHITNet: A Complementary to Harmonious Information Transfer Network for Infrared and Visible Image Fusion
class TrainLoader(torch.utils.data.Dataset):
    def __init__(self, ir_folder: pathlib.Path, vi_folder: pathlib.Path, patch_size=128):
        super(TrainLoader, self).__init__()
        self.ps = patch_size
        self.ir_list = [x for x in sorted(ir_folder.glob('*')) if x.suffix in ['.png', '.jpg', '.bmp']]
        self.vi_list = [x for x in sorted(vi_folder.glob('*')) if x.suffix in ['.png', '.jpg', '.bmp']]

    def get_patch(self, ir, vis):
        H, W = ir.shape[1], ir.shape[2]
        x, y = np.random.randint(10, H-10-self.ps+1), np.random.randint(10, W-10-self.ps+1)
        ir_crop = ir[:, x:x+self.ps, y:y+self.ps]
        vis_crop = vis[:, x:x+self.ps, y:y+self.ps]
        return ir_crop, vis_crop
    
    def __getitem__(self, index):
        ir_path = self.ir_list[index]
        vi_path = self.vi_list[index]
        assert ir_path.name == vi_path.name, f"Mismatch ir:{ir_path.name} vi:{vi_path.name}."
        # ir = self.imread(path=ir_path, flags=cv2.IMREAD_GRAYSCALE)
        # vi = self.imread(path=vi_path, flags=cv2.IMREAD_GRAYSCALE)
        ir = self.imread(path=ir_path, mode="L")
        vi = self.imread(path=vi_path, mode="RGB")
        ir_crop, vis_crop = self.get_patch(ir, vi)
        return ir_crop, vis_crop

    def __len__(self):
        return len(self.ir_list)

    # @staticmethod
    # def imread(path: pathlib.Path, flags=cv2.IMREAD_GRAYSCALE):
    #     im_cv = cv2.imread(str(path), flags)
    #     assert im_cv is not None, f"Image {str(path)} is invalid."
    #     im_ts = kornia.utils.image_to_tensor(im_cv / 255.).type(torch.FloatTensor)
    #     return im_ts

    from PIL import Image

    @staticmethod
    def imread(path: pathlib.Path, mode='RGB'):
        #print(f"Attempting to read image from: {path}")

        if not path.is_file():
            raise FileNotFoundError(f"Image path does not exist: {path}")

        # 尝试用 PIL 打开图像
        try:
            im_pil = Image.open(path)

            # # 根据模式转换图像
            # if mode == 'RGB':
            #     im_pil = im_pil.convert("RGB")  # 转换为 RGB 格式
            # elif mode == 'L':
            im_pil = im_pil.convert("L")  # 转换为灰度格式

            # 将 PIL 图像转换为 NumPy 数组
            im_np = np.array(im_pil)

            # # 对于 RGB 转换为 BGR
            # if mode == 'RGB':
            #     im_np = cv2.cvtColor(im_np, cv2.COLOR_RGB2BGR)

            # 标准化并转换为张量
            im_ts = kornia.utils.image_to_tensor(im_np / 255.).type(torch.FloatTensor)
            return im_ts
        except Exception as e:
            raise RuntimeError(f"Failed to load image with PIL: {e}")


