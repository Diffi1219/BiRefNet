import random
from pathlib import Path
import numpy as np
from tqdm import tqdm
from PIL import Image
from torch.utils import data
from torchvision import transforms

from image_proc import preproc
from config import Config
from utils import path_to_image


Image.MAX_IMAGE_PIXELS = None       # remove DecompressionBombWarning
config = Config()
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
_class_labels_TR_sorted = (
    'Airplane, Ant, Antenna, Archery, Axe, BabyCarriage, Bag, BalanceBeam, Balcony, Balloon, Basket, BasketballHoop, Beatle, Bed, Bee, Bench, Bicycle, '
    'BicycleFrame, BicycleStand, Boat, Bonsai, BoomLift, Bridge, BunkBed, Butterfly, Button, Cable, CableLift, Cage, Camcorder, Cannon, Canoe, Car, '
    'CarParkDropArm, Carriage, Cart, Caterpillar, CeilingLamp, Centipede, Chair, Clip, Clock, Clothes, CoatHanger, Comb, ConcretePumpTruck, Crack, Crane, '
    'Cup, DentalChair, Desk, DeskChair, Diagram, DishRack, DoorHandle, Dragonfish, Dragonfly, Drum, Earphone, Easel, ElectricIron, Excavator, Eyeglasses, '
    'Fan, Fence, Fencing, FerrisWheel, FireExtinguisher, Fishing, Flag, FloorLamp, Forklift, GasStation, Gate, Gear, Goal, Golf, GymEquipment, Hammock, '
    'Handcart, Handcraft, Handrail, HangGlider, Harp, Harvester, Headset, Helicopter, Helmet, Hook, HorizontalBar, Hydrovalve, IroningTable, Jewelry, Key, '
    'KidsPlayground, Kitchenware, Kite, Knife, Ladder, LaundryRack, Lightning, Lobster, Locust, Machine, MachineGun, MagazineRack, Mantis, Medal, MemorialArchway, '
    'Microphone, Missile, MobileHolder, Monitor, Mosquito, Motorcycle, MovingTrolley, Mower, MusicPlayer, MusicStand, ObservationTower, Octopus, OilWell, '
    'OlympicLogo, OperatingTable, OutdoorFitnessEquipment, Parachute, Pavilion, Piano, Pipe, PlowHarrow, PoleVault, Punchbag, Rack, Racket, Rifle, Ring, Robot, '
    'RockClimbing, Rope, Sailboat, Satellite, Scaffold, Scale, Scissor, Scooter, Sculpture, Seadragon, Seahorse, Seal, SewingMachine, Ship, Shoe, ShoppingCart, '
    'ShoppingTrolley, Shower, Shrimp, Signboard, Skateboarding, Skeleton, Skiing, Spade, SpeedBoat, Spider, Spoon, Stair, Stand, Stationary, SteeringWheel, '
    'Stethoscope, Stool, Stove, StreetLamp, SweetStand, Swing, Sword, TV, Table, TableChair, TableLamp, TableTennis, Tank, Tapeline, Teapot, Telescope, Tent, '
    'TobaccoPipe, Toy, Tractor, TrafficLight, TrafficSign, Trampoline, TransmissionTower, Tree, Tricycle, TrimmerCover, Tripod, Trombone, Truck, Trumpet, Tuba, '
    'UAV, Umbrella, UnevenBars, UtilityPole, VacuumCleaner, Violin, Wakesurfing, Watch, WaterTower, WateringPot, Well, WellLid, Wheel, Wheelchair, WindTurbine, Windmill, WineGlass, WireWhisk, Yacht'
)
class_labels_TR_sorted = _class_labels_TR_sorted.split(', ')


class MyData(data.Dataset):
    def __init__(self, datasets, data_size, is_train=True, cfg=None, *, include_image_path=False):
        # data_size is None when using dynamic_size or data_size is manually set to None (for inference in the original size).
        self.config = cfg or config
        self.is_train = is_train
        self.include_image_path = include_image_path
        self.data_size = data_size
        self.load_all = self.config.load_all
        self.device = self.config.device

        if self.is_train and self.config.auxiliary_classification:
            self.cls_name2id = {_name: _id for _id, _name in enumerate(class_labels_TR_sorted)}
        self.transform_image = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ])
        self.transform_label = transforms.Compose([
            transforms.ToTensor(),
        ])
        dataset_root = Path(self.config.dataset_root or Path(self.config.data_root_dir) / self.config.task)
        self.image_paths = []
        self.label_paths = []
        for dataset in datasets.split('+'):
            split = dataset_root / dataset
            images = self._index_by_stem(split / 'image')
            labels = self._index_by_stem(split / 'label')
            missing = images.keys() - labels.keys()
            if not images or missing:
                raise ValueError(f'{split}: {len(images)} images, missing labels for {sorted(missing)[:5]}')
            for stem in sorted(images):
                self.image_paths.append(str(images[stem]))
                self.label_paths.append(str(labels[stem]))

        if self.load_all:
            self.images_loaded, self.labels_loaded = [], []
            self.class_labels_loaded = []
            # for image_path, label_path in zip(self.image_paths, self.label_paths):
            for image_path, label_path in tqdm(zip(self.image_paths, self.label_paths), total=len(self.image_paths)):
                _image, _label = self._read_pair(image_path, label_path)
                self.images_loaded.append(_image)
                self.labels_loaded.append(_label)
                self.class_labels_loaded.append(
                    self._class_label(label_path)
                )

    @staticmethod
    def _index_by_stem(folder):
        indexed = {}
        for path in folder.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            stem = path.stem.casefold()
            if stem in indexed:
                raise ValueError(f'Duplicate filenames in {folder}: {indexed[stem].name}, {path.name}')
            indexed[stem] = path
        return indexed

    def _read_pair(self, image_path, label_path):
        image = path_to_image(image_path, size=self.data_size, color_type='rgb')
        label = path_to_image(label_path, size=self.data_size, color_type='gray', binary_mask=self.config.binary_masks)
        return image, label

    def _class_label(self, label_path):
        if self.is_train and self.config.auxiliary_classification:
            return self.cls_name2id[Path(label_path).name.split('#')[3]]
        return -1

    def __getitem__(self, index):
        if self.load_all:
            image = self.images_loaded[index].copy()
            label = self.labels_loaded[index]
            class_label = self.class_labels_loaded[index]
        else:
            image, label = self._read_pair(self.image_paths[index], self.label_paths[index])
            class_label = self._class_label(self.label_paths[index])

        # loading image and label
        if self.is_train:
            if self.config.background_color_synthesis:
                image.putalpha(label)
                array_image = np.array(image)
                array_foreground = array_image[:, :, :3].astype(np.float32)
                array_mask = (array_image[:, :, 3:] / 255).astype(np.float32)
                array_background = np.zeros_like(array_foreground)
                choice = random.random()
                if choice < 0.4:
                    # Black/Gray/White backgrounds
                    array_background[:, :, :] = random.randint(0, 255)
                elif choice < 0.8:
                    # Background color that similar to the foreground object. Hard negative samples.
                    foreground_pixel_number = np.sum(array_mask > 0)
                    color_foreground_mean = np.mean(array_foreground * array_mask, axis=(0, 1)) * (np.prod(array_foreground.shape[:2]) / foreground_pixel_number)
                    color_up_or_down = random.choice((-1, 1))
                    # Up or down for 20% range from 255 or 0, respectively.
                    color_foreground_mean += (255 - color_foreground_mean if color_up_or_down == 1 else color_foreground_mean) * (random.random() * 0.2) * color_up_or_down
                    array_background[:, :, :] = color_foreground_mean
                else:
                    # Any color
                    for idx_channel in range(3):
                        array_background[:, :, idx_channel] = random.randint(0, 255)
                array_foreground_background = array_foreground * array_mask + array_background * (1 - array_mask)
                image = Image.fromarray(array_foreground_background.astype(np.uint8))
            image, label = preproc(image, label, preproc_methods=self.config.preproc_methods, binary_mask=self.config.binary_masks)
        # else:
        #     if _label.shape[0] > 2048 or _label.shape[1] > 2048:
        #         _image = cv2.resize(_image, (2048, 2048), interpolation=cv2.INTER_LINEAR)
        #         _label = cv2.resize(_label, (2048, 2048), interpolation=cv2.INTER_LINEAR)

        # At present, we use fixed sizes in inference, instead of consistent dynamic size with training.
        if self.is_train:
            if self.config.dynamic_size is None:
                image, label = self.transform_image(image), self.transform_label(label)
        else:
            size_div_32 = (int(image.size[0] // 32 * 32), int(image.size[1] // 32 * 32))
            if image.size != size_div_32:
                image = image.resize(size_div_32)
                resample = Image.Resampling.NEAREST if self.config.binary_masks else Image.Resampling.BICUBIC
                label = label.resize(size_div_32, resample)
            image, label = self.transform_image(image), self.transform_label(label)

        if self.is_train:
            return image, label, class_label
        label_path = self.label_paths[index]
        if self.include_image_path:
            return image, label, (label_path, self.image_paths[index])
        return image, label, label_path

    def __len__(self):
        return len(self.image_paths)


def custom_collate_fn(batch):
    if config.dynamic_size:
        dynamic_size = tuple(sorted(config.dynamic_size))
        dynamic_size_batch = (random.randint(dynamic_size[0][0], dynamic_size[0][1]) // 32 * 32, random.randint(dynamic_size[1][0], dynamic_size[1][1]) // 32 * 32) # select a value randomly in the range of [dynamic_size[0/1][0], dynamic_size[0/1][1]].
        data_size = dynamic_size_batch
    else:
        data_size = config.size
    new_batch = []
    transform_image = transforms.Compose([
        transforms.Resize(data_size[::-1]),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
    ])
    transform_label = transforms.Compose([
        transforms.Resize(data_size[::-1]),
        transforms.ToTensor(),
    ])
    for image, label, class_label in batch:
        new_batch.append((transform_image(image), transform_label(label), class_label))
    return data._utils.collate.default_collate(new_batch)
