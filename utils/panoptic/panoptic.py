import glob
import json
import logging
import os

import numpy as np
import tqdm

from mv_nrsfm.utils.misc import ensuredir
from mv_nrsfm.utils.normalization import PoseDatasetBase
from mv_nrsfm.utils.panoptic.panoptic_utils import projectPoints


class Panoptic(PoseDatasetBase):

    def __init__(self, data_path, train=True, subjects=None, cameras=None, n_cams=-1, seqs=1, use_cache=True,
                 cache_path='../panoptic_custom_data/', N=19, fix_frames=True):
        """
        Initialize the Panoptic class.

        Args:
            data_path (str): The path to the data.
            train (bool): Whether the data is for training. Default is True.
            subjects (list): The subjects to be included. Default is None.
            cameras (list): The cameras to be used. Default is None.
            n_cams (int): The number of cameras. Default is -1.
            seqs (int): The number of sequences. Default is 1.
            use_cache (bool): Whether to use cache. Default is True.
            cache_path (str): The path to the cache. Default is '../panoptic_custom_data/'.

        Raises:
            FileNotFoundError: If the data path does not exist.
        """
        logging.info(
            f"Initializing Panoptic with data_path={data_path}, train={train}, subjects={subjects}, cameras={cameras}, n_cams={n_cams}, seqs={seqs}, use_cache={use_cache}, cache_path={cache_path}.")

        try:
            self.cameras = cameras
            self.cache_path = cache_path
            self.fix_frames = fix_frames

            if subjects is None:
                if train:
                    # subjects = ['160224_haggling1', '160226_haggling1', '160422_haggling1', '160422_ultimatum1',
                    #             '160906_band1', '160906_band2', '160906_band3', '160906_ian1',
                    #             '160906_ian2', '160906_ian3', '160906_ian5', '160906_pizza1', '161029_flute1',
                    #             '161029_piano1', '161029_piano2', '161029_piano3', '161029_piano4',
                    #             '170221_haggling_b1', '170221_haggling_b2', '170221_haggling_b3', '170221_haggling_m1',
                    #             '170221_haggling_m2', '170221_haggling_m3', '170224_haggling_a1',
                    #             '170224_haggling_a2', '170224_haggling_a3', '170224_haggling_b1', '170224_haggling_b2',
                    #             '170224_haggling_b3', '170228_haggling_a1', '170228_haggling_a2',
                    #             '170228_haggling_a3', '170228_haggling_b1', '170228_haggling_b2', '170228_haggling_b3',
                    #             '170307_dance5', '170404_haggling_a1', '170404_haggling_a2',
                    #             '170404_haggling_a3', '170404_haggling_b1', '170404_haggling_b2', '170404_haggling_b3',
                    #             '170407_haggling_a1', '170407_haggling_a2', '170407_haggling_a3',
                    #             '170407_haggling_b1', '170407_haggling_b2', '170407_haggling_b3', '170407_office2',
                    #             '170915_office1', '171026_cello3', '171026_pose1', '171026_pose2', '171026_pose3',
                    #             '171204_pose1', '171204_pose2', '171204_pose3', '171204_pose4', '171204_pose5',
                    #             '171204_pose6']

                    subjects = [
                        "160224_haggling1",
                        # "160224_mafia1",
                        # "160224_mafia2",
                        # "160224_ultimatum1",
                        # "160224_ultimatum2",
                        "160226_haggling1",
                        # "160226_mafia1",
                        # "160226_mafia2",
                        # "160226_ultimatum1",
                        # "160317_moonbaby1",
                        # "160317_moonbaby2",
                        # "160317_moonbaby3",
                        # "160401_ian1",
                        # "160401_ian2",
                        # "160401_ian3",
                        "160906_band1",
                        "160906_band2",
                        "160906_band3",
                        "160906_band4",
                        "160906_ian1",
                        "160906_ian2",
                        "160906_ian3",
                        "160906_ian5",
                        "160906_pizza1",
                        # "161029_flute1",
                        # "161029_piano1",
                        # "161029_piano2",
                        # "161029_piano3",
                        # "161029_piano4",
                        "161202_haggling1",
                        "170221_haggling_b1",
                        "170221_haggling_b2",
                        "170221_haggling_b3",
                        "170221_haggling_m1",
                        "170221_haggling_m2",
                        "170221_haggling_m3",
                        "170224_haggling_a1",
                        "170224_haggling_a2",
                        "170224_haggling_a3",
                        "170224_haggling_b1",
                        "170224_haggling_b2",
                        "170224_haggling_b3",
                        "170228_haggling_a1",
                        "170228_haggling_a2",
                        "170228_haggling_a3",
                        "170228_haggling_b1",
                        "170228_haggling_b2",
                        "170228_haggling_b3",
                        # "170307_dance1",
                        # "170307_dance2",
                        # "170307_dance3",
                        # "170307_dance4",
                        # "170307_dance5",
                        # "170307_dance6",
                        "170404_haggling_a1",
                        "170404_haggling_a2",
                        # "170404_haggling_a3",
                        "170407_office2",
                        "170915_office1",
                        # "170915_toddler2",
                        # "170915_toddler3",
                        # "170915_toddler4",
                        # "171026_cello1",
                        # "171026_cello2",
                        # "171026_cello3",
                        # "171026_pose1",
                        # "171026_pose2",
                        # "171026_pose3",
                        # "171204_pose1",
                        # "171204_pose2",
                        # "171204_pose3",
                        # "171204_pose4",
                        # "171204_pose5",
                        # "171204_pose6",
                    ]
                else:
                    subjects = ['160906_pizza1', '160422_haggling1', '160906_ian5', '160906_band4',
                                '160422_ultimatum1', '161029_piano4', '170221_haggling_b3']
                    # subjects = ['160226_haggling1', '160422_ultimatum1', '160906_band1', '160906_band2', '160906_band3',
                    #             '160906_ian1',
                    #             '160906_ian2', '160906_ian3', '160906_ian5', '160906_pizza1', '161029_flute1',
                    #             '161029_piano1', '161029_piano2', '161029_piano3', '161029_piano4',
                    #             '170221_haggling_b1', '170221_haggling_b2']

            self.extended_data_list = []

            self.seq_cameras = {}
            self.seq_names = []

            self.seq_skels = {}

            self.train = train
            self.n_cams = n_cams
            self.N = N

            ensuredir(self.cache_path)

            npy_data_list = glob.glob(f'{self.cache_path}/*npy')

            self.get_camera_details(data_path, subjects)

            for seq_name in subjects:
                hd_skel_json_path = data_path + seq_name + '/hdPose3d_stage1_coco19/'
                try:
                    if any(seq_name in _ for _ in npy_data_list) and use_cache:
                        print(f"loading '{seq_name}' from cache...")
                        self.extended_data_list = np.concatenate([self.extended_data_list,
                                                                  np.load(f'{self.cache_path}scenario_{seq_name}.npy',
                                                                          allow_pickle=True)])
                        print(f"loading '{seq_name} scenario ' from cache...")
                        self.seq_skels = np.load(f'{self.cache_path}scenario_{seq_name}_skels.npy',
                                                 allow_pickle=True).item()
                    else:
                        print(f"creating '{seq_name}' dataset...")
                        self.seq_names.append(seq_name)
                        # hd_skel_json_path = data_path + seq_name + '/hdPose3d_stage1_coco19/'

                        temp_data_list = []
                        skel_points = {}
                        for skels in tqdm.tqdm(os.listdir(hd_skel_json_path)):
                            skel_json_fname = hd_skel_json_path + skels

                            if not os.path.isdir(skel_json_fname) and os.stat(skel_json_fname).st_size != 0:
                                frame_idx = int(skels[-13:-5])
                                with open(skel_json_fname) as dfile:
                                    bframe = json.load(dfile)
                                    bodies = []

                                    # Cycle through all detected bodies
                                    for b, body in enumerate(bframe['bodies']):
                                        pose_xyz = np.array(body['joints19']).reshape((-1, 4))
                                        if self.N == 17:
                                            logging.debug(f"Mapping landmarks from 19 to 17.")
                                            # print(pose_xyz)
                                            pose_xyz = self.map_landmarks_19_to_17(pose_xyz)
                                        if self.N == 167:
                                            pose_xyz = self.map_landmarks_19_to_17(pose_xyz)
                                            pose_xyz, connections = self.expand_landmarks(pose_xyz, num_samples=10)

                                        bodies.append(pose_xyz)
                                        data_details = self.data_handler(seq_name, frame_idx, b, pose_xyz)
                                        if data_details is not None:
                                            temp_data_list.append(data_details)
                                    skel_points[frame_idx] = bodies

                            self.seq_skels[seq_name] = skel_points
                        with open(f'{self.cache_path}scenario_{seq_name}.npy', 'wb') as f:
                            np.save(f, np.asarray(temp_data_list))
                        with open(f'{self.cache_path}scenario_{seq_name}_skels.npy', 'wb') as f:
                            np.save(f, self.seq_skels)
                        self.extended_data_list = np.concatenate([self.extended_data_list, np.asarray(temp_data_list)])
                except FileNotFoundError:
                    logging.error(f"Data path {hd_skel_json_path} does not exist.")
                    continue
                except Exception as e:
                    logging.error(f"Error in initializing Panoptic: {e}")
                    continue
        except FileNotFoundError:
            logging.error(f"Data path {hd_skel_json_path} does not exist.")
            raise
        except Exception as e:
            logging.error(f"Error in initializing Panoptic: {e}")
            raise

    def __len__(self):
        """
        Get the length of the extended data list.

        Returns:
            int: The length of the extended data list.
        """
        logging.debug("Getting the length of the extended data list.")
        try:
            length = len(self.extended_data_list)
        except Exception as e:
            logging.error(f"Error in getting the length of the extended data list: {e}")
            raise
        logging.debug(f"The length of the extended data list is {length}.")
        return length

    def __getitem__(self, i):
        """
        Get the item at index i from the extended data list.

        Args:
            i (int): The index of the item to get.

        Returns:
            list: The item at index i from the extended data list.

        Raises:
            IndexError: If i is out of the range of the extended data list.
        """
        # logging.info(f"Getting the item at index {i} from the extended data list.")
        try:
            _data = self.extended_data_list[i]
            seq_name = _data['seq_name']
            frame_idx = _data['frame_idx']
            body_idx = _data['body_idx']
            poses_xyz = _data['pose_xyz']
            hd_cameras = self.seq_cameras[seq_name]

            proj_list, orig_proj_list, X_list, scale_list = [], [], [], []

            if self.cameras is None:
                if self.fix_frames:
                    np.random.seed(frame_idx)
                cam_id_list = np.random.choice(range(len(self.seq_cameras[seq_name])), self.n_cams, replace=False)
            else:
                cam_id_list = self.cameras

            P = poses_xyz.reshape(-1, 4)
            P = P[:, :3]

            for cam_id in cam_id_list:
                params = hd_cameras[cam_id]
                X = params['R'].dot(P.T).T
                X = X.reshape(-1, self.N * 3)  # shape=(length, 3*n_joints)

                X = np.asarray(X)
                X, scale = self._normalize_3d(X)
                X = X.astype(np.float32)
                scale = scale.astype(np.float32)

                proj = projectPoints(P.T, params['K'], params['R'], params['t'], params['distCoef'])

                proj = proj[0:2, :].T

                orig_proj_list.append(proj)
                proj = proj.reshape(-1, self.N * 2)  # shape=(length, 2*n_joints)

                proj = self._normalize_2d(proj)
                proj = proj.astype(np.float32)

                proj = proj.reshape(self.N, 2)
                proj_list.append(proj)
                X_list.append(X.reshape(self.N, 3))
                scale_list.append(scale)

            return proj_list, orig_proj_list, X_list, scale_list, seq_name, frame_idx, body_idx, cam_id_list
        except IndexError:
            logging.error(f"Index {i} is out of the range of the extended data list.")
            raise
        except Exception as e:
            logging.error(f"Error in getting the item at index {i} from the extended data list: {e}")
            raise

    def map_landmarks_19_to_17(self, landmarks_19):

        """
        Maps the 19 landmarks to 17 landmarks by discarding the 'Neck' and 'BodyCenter' landmarks.

        This function takes a list of 19 landmarks as input, discards the 'Neck' and 'BodyCenter' landmarks,
        and returns a list of 17 landmarks. The mapping is done based on a predefined dictionary.

        Args:
            landmarks_19 (list): A list of 19 landmarks.

        Returns:
            numpy.ndarray: A numpy array of 17 landmarks after mapping.

        """

        mapping = {
            1: 0,  # Nose
            15: 1,  # Left Eye
            17: 2,  # Right Eye
            16: 3,  # Left Ear
            18: 4,  # Right Ear
            3: 5,  # Left Shoul der
            9: 6,  # Right Shoulder
            4: 7,  # Left Elbow
            10: 8,  # Right Elbow
            5: 9,  # Left Wrist
            11: 10,  # Right Wrist
            6: 11,  # Left Hip
            12: 12,  # Right Hip
            7: 13,  # Left Knee
            13: 14,  # Right Knee
            8: 15,  # Left Ankle
            14: 16,  # Right Ankle

            0: None,  # Discard (Neck in the 19 landmarks set)
            2: None,  # Discard (BodyCenter in the 19 landmarks set)
        }

        landmarks_17 = [None] * 17  # Initialize with None

        for i, landmark in enumerate(landmarks_19):
            mapped_index = mapping.get(i)
            if mapped_index is not None:
                landmarks_17[mapped_index] = landmark

        return np.array(landmarks_17)

    def expand_landmarks(self, landmarks,
                         connections=([0, 3], [0, 4], [3, 5], [5, 7], [7, 9], [3, 11], [11, 13], [13, 15], [4, 6],
                                      [6, 8], [8, 10], [4, 12], [12, 14], [14, 16], [11, 12]), num_samples=3):
        new_landmarks = np.copy(landmarks)
        new_connections = connections.copy()

        for connection in connections:
            start, end = landmarks[connection[0]], landmarks[connection[1]]
            step = (end - start) / (num_samples + 1)

            for i in range(1, num_samples + 1):
                new_point = start + i * step
                new_landmarks = np.append(new_landmarks, [new_point], axis=0)

                if i == 1:
                    new_connections.append([connection[0], len(new_landmarks) - 1])
                else:
                    new_connections.append([len(new_landmarks) - 2, len(new_landmarks) - 1])

                if i == num_samples:
                    new_connections.append([len(new_landmarks) - 1, connection[1]])

        return new_landmarks, new_connections

    def data_handler(self, seq_name, frame_idx, b, pose_xyz):
        """
        Handles the data for a given sequence name, frame index, body index, and pose.

        Args:
            seq_name (str): The name of the sequence.
            frame_idx (int): The index of the frame.
            b (int): The index of the body.
            pose_xyz (np.ndarray): The pose in xyz coordinates.

        Returns:
            dict: A dictionary containing the sequence name, frame index, body index, and pose.
        """
        # logging.info(
        #     f"Handling data for sequence name {seq_name}, frame index {frame_idx}, body index {b}, and pose {pose_xyz}.")
        try:
            return dict(seq_name=seq_name, frame_idx=frame_idx, body_idx=b, pose_xyz=pose_xyz)
        except Exception as e:
            logging.error(f"Error in handling data: {e}")
            raise

    def get_camera_details(self, data_path, subjects):
        """
        Gets the details of the cameras for the given data path and subjects.

        Args:
            data_path (str): The path to the data.
            subjects (list): The subjects to be included.

        Raises:
            FileNotFoundError: If the camera details file does not exist.
        """
        logging.info(f"Getting camera details for data path {data_path} and subjects {subjects}.")
        try:
            camera_cache = glob.glob(f'{self.cache_path}scenario_cameras.npy')
            if len(camera_cache) == 1:
                logging.info('Loading camera details from cache.')
                self.seq_cameras = np.load(f'{self.cache_path}scenario_cameras.npy', allow_pickle=True).item()
            else:
                logging.info('Generating camera details.')
                for seq_name in subjects:
                    hd_cameras = self.load_cameras(
                        camera_path=data_path + seq_name + '/calibration_{0}.json'.format(seq_name))
                    self.seq_cameras[seq_name] = hd_cameras
                logging.info(f'Saving camera details -- path: {self.cache_path}scenario_cameras.npy')
                with open(f'{self.cache_path}scenario_cameras.npy', 'wb') as f:
                    np.save(f, self.seq_cameras)
        except FileNotFoundError:
            logging.error(f"Camera details file {self.cache_path}scenario_cameras.npy does not exist.")
            raise
        except Exception as e:
            logging.error(f"Error in getting camera details: {e}")
            raise

    def load_cameras(self, camera_path):
        """
        Load camera calibration parameters.

        Args:
            camera_path (str): The path to the camera calibration file.

        Returns:
            list: A list of dictionaries containing the camera calibration parameters for HD cameras.

        Raises:
            FileNotFoundError: If the camera calibration file does not exist.
            json.JSONDecodeError: If the camera calibration file is not a valid JSON file.
        """
        logging.info(f"Loading camera calibration parameters from {camera_path}.")

        try:
            with open(camera_path) as cfile:
                calib = json.load(cfile)
        except FileNotFoundError:
            logging.error(f"Camera calibration file {camera_path} does not exist.")
            return []
            # raise
        except json.JSONDecodeError:
            logging.error(f"Camera calibration file {camera_path} is not a valid JSON file.")
            return []
            # raise

        # Cameras are identified by a tuple of (panel#,node#)
        cameras = {(cam['panel'], cam['node']): cam for cam in calib['cameras']}

        # Convert data into numpy arrays for convenience
        for k, cam in cameras.items():
            cam['K'] = np.matrix(cam['K'])
            cam['distCoef'] = np.array(cam['distCoef'])
            cam['R'] = np.matrix(cam['R'])
            cam['t'] = np.array(cam['t']).reshape((3, 1))

        # Choose only HD cameras for visualization
        hd_cam_idx = zip([0] * 30, range(0, 30))
        hd_cameras = [cameras[cam].copy() for cam in hd_cam_idx]
        logging.info(f"Loaded camera calibration parameters from {camera_path}.")

        return hd_cameras
