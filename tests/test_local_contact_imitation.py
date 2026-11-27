from types import SimpleNamespace

import numpy as np

from embodied_project.strategies.neural_contact import local_imitation as bc
from embodied_project.tasks import TASKS


def test_detector_mount_keeps_project_relative_artifact_ref(tmp_path):
    project=tmp_path/"project"
    project.mkdir()
    volume=tmp_path/"volume"
    volume.mkdir()
    (volume/"detector.pt").write_bytes(b"weights")
    mount=project/"weights"
    try:
        mount.symlink_to(volume,target_is_directory=True)
    except OSError:
        import pytest
        pytest.skip("Directory symlink creation unavailable")
    actual,ref=bc.source_location(project,"weights/detector.pt")
    assert actual==volume/"detector.pt" and ref=="weights/detector.pt"


def test_executable_local_labels_and_programmed_lift_use_one_nominal(monkeypatch):
    class Student:
        task = "lift"
        required_cameras = ()
        diagnostics = {}

        def __init__(self):
            self.planner = SimpleNamespace(motion_phase=("right",1,0,8))
            self.last_nominal = np.zeros((2,6), dtype=np.float32)
            self.last_nominal[1,-1] = .5
            self.advances = 0

        def prepare(self, obs):
            self.advances += 1
            phase = self.planner.motion_phase[1]
            if phase == 3:
                return None
            return SimpleNamespace(arm="right",phase=phase,nominal=self.last_nominal[1].copy(),measured=self.last_nominal[1].copy(),
                                   window=np.zeros((4,48),np.float32))

        def act(self, obs, action=None):
            result = self.last_nominal.copy()
            if action is not None:
                result[1]=bc.local.decode_action(result[1],action)
            return result

    class Teacher:
        def __init__(self, source, *args, **kwargs):
            self.source = source
            self.source.observe_action = lambda *a:None
            self.last_place_command = {}
            self.observed = []

        def __call__(self, obs):
            x = self.source(obs)
            self.observed.append(self.source.phase[1])
            x[1,0] += 2*bc.local.LIMITS_RAD[0]
            return x

    monkeypatch.setattr(bc,"CartesianTeacher",Teacher)
    student=Student()
    recorder=bc.LocalTeacherRollout(student,"lift")
    local_command=recorder({})
    np.testing.assert_allclose(local_command[1,0],bc.local.LIMITS_RAD[0])
    _,_,_,normalized,unbounded,nominal,issued,_=recorder.rows[0]
    np.testing.assert_allclose(bc.local.decode_action(nominal,normalized),issued)
    assert normalized[0]==1 and unbounded[0]>bc.local.LIMITS_RAD[0]
    student.planner.motion_phase=("right",3,0,8)
    np.testing.assert_array_equal(recorder({}),student.last_nominal)
    assert len(recorder.rows)==1 and recorder.teacher.observed==[1,3] and student.advances==2
    assert recorder.max_programmed_error==recorder.max_label_replay_error==0.


def test_eai_prior_masks_unobserved_planner_state_and_uses_real_joint_delta(monkeypatch):
    class Source:
        layout=TASKS["lift"]
        def read_joints(self, ident):
            q=np.arange(6*6,dtype=np.float32).reshape(6,6)*.01+9.
            return np.arange(6)/20,q*3,(q+.04)*3
        def synchronized_frames_at(self, ident, cams, indices):
            for idx in indices:
                yield idx,{k:np.full((8,8,3),idx,np.uint8) for k in cams}
    class Detector:
        def measure(self,rgb):
            output=np.zeros((len(rgb),2,2,7),np.float32)
            output[:,:,0,0]=rgb[:,:,0,0,0]
            return output
    monkeypatch.setattr(bc,"contact_segments",lambda gripper,task:{1:(0,2),2:(2,4),3:(4,5)})
    values=bc.pack(bc.real_episode(Source(),7,SimpleNamespace(scale=[3.]*6),Detector(),2))
    assert values["phase"].tolist()==[1,1,2,2]
    assert np.count_nonzero(values["obs"][:,:,28:40])==0
    assert values["obs"][:,-1,0].tolist()==[1,1,3,3]
    np.testing.assert_allclose(values["raw_delta_rad"],.04,atol=2e-6)
    np.testing.assert_array_equal(values["obs"][2],np.repeat(values["obs"][2,:1],4,axis=0))
