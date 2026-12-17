"""Decode the supplied LuMoSDK V200R001C00B014 asset schema.

Only Protobuf is needed; no vendor binary, ROS, or old generated Python code.
Imports stay lazy so the capture program's demo uses the standard library only.
"""

from functools import lru_cache
import math
from pathlib import Path
from modules.capture.common.paths import SDK_ROOT


@lru_cache(maxsize=1)
def frame_type():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    description = descriptor_pb2.FileDescriptorSet.FromString(
        (SDK_ROOT / "fzmotion/LusterFrameStruct.desc").read_bytes()
    )
    pool = descriptor_pool.DescriptorPool()
    for file in description.file:
        pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("LusterFrameData.Frame"))


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("SDK 资产包含非有限数值")
    return value


def _scalars(message):
    return {field.name: _finite(getattr(message, field.name))
            for field in message.DESCRIPTOR.fields}


def _pose(message):
    return {"id": message.Id, "name": message.Name,
            **{axis.lower(): _finite(getattr(message, axis))
               for axis in ("X", "Y", "Z", "qx", "qy", "qz", "qw")}}


def _markers(messages):
    result, ids = [], set()
    for marker in messages:
        if marker.Id in ids:
            raise ValueError("重复的散点 ID")
        ids.add(marker.Id)
        result.append({"id": marker.Id, "name": marker.Name,
                       **{axis.lower(): _finite(getattr(marker, axis)) for axis in ("X", "Y", "Z")}})
    return result


def _bones(messages):
    result, ids = [], set()
    for bone in messages:
        if bone.Id in ids:
            raise ValueError("同一骨架内存在重复的关节 ID")
        ids.add(bone.Id)
        result.append({**_pose(bone), "parent_id": bone.ParentId,
                       "confidence": _finite(bone.Confidence),
                       **{f"angle_{axis.lower()}": _finite(getattr(bone, f"Angle{axis}"))
                          for axis in "XYZ"}})
    return result


def _unique_assets(messages):
    ids = [message.Id for message in messages]
    if len(set(ids)) != len(ids):
        raise ValueError("同一资产类别内存在重复的资产 ID")


def decode_frame(packet):
    """Preserve markers, rigid bodies, skeletons, hands and native clocks."""
    from google.protobuf.message import DecodeError

    frame = frame_type()()
    try:
        frame.ParseFromString(packet)
    except DecodeError as exc:
        raise ValueError("数据不是有效的 LuMoSDK Protobuf 帧") from exc
    fields = {field.name for field, _ in frame.ListFields()}
    if not fields:
        raise ValueError("空消息或没有已知 LuMoSDK 帧字段")
    for messages in (frame.rigidBodys, frame.customSkeleton, frame.skeletons):
        _unique_assets(messages)
    rigid_bodies = [{**_pose(body), "is_tracked": body.IsTrack, "quality_grade": body.QualityGrade,
                     **{name: _scalars(getattr(body, name)) for name in
                        ("speeds", "acceleratedSpeeds", "eulerAngle", "palstance", "accpalstance")}}
                    for body in frame.rigidBodys]
    custom_skeletons = [{"id": skeleton.Id, "name": skeleton.Name, "type": skeleton.Type,
                         "bones": _bones(skeleton.customSkeletonBones)} for skeleton in frame.customSkeleton]
    skeletons = [{"id": skeleton.Id, "name": skeleton.Name, "is_tracked": skeleton.IsTrack,
                  "bones": _bones(skeleton.skeletonBones), "robot_name": skeleton.RobotName,
                  "hand_type_name": skeleton.handTypeName,
                  "motor_angles": {name: _finite(value) for name, value in skeleton.MotorAngle.items()},
                  "hand_motor_angles": {name: _finite(value) for name, value in skeleton.handMortorAngle.items()}}
                 for skeleton in frame.skeletons]
    return {
        "frame_number": frame.FrameId,
        "source_timestamp": frame.TimeStamp if "TimeStamp" in fields else None,
        "camera_sync_timestamp": frame.uCameraSyncTime if "uCameraSyncTime" in fields else None,
        "broadcast_timestamp": frame.uBroadcastTime if "uBroadcastTime" in fields else None,
        "marker_sets": len(frame.markerSet),
        "rigid_body_count": len(frame.rigidBodys),
        "markers": _markers(frame.markers),
        "rigid_bodies": rigid_bodies,
        "custom_skeletons": custom_skeletons,
        "skeletons": skeletons,
        "marker_set_data": [{"name": group.Name, "markers": _markers(group.markers)} for group in frame.markerSet],
    }
