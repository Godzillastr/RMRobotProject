# FZMotion asset-frame schema

`LusterFrameStruct.proto` is copied unchanged from the user-supplied
`SDK/LuMoSDK__V200R001C00B014.zip`, member
`LuMoSDK__V200R001C00B014/sample/Python/LuMoSDKPy/LusterFrameStruct.proto`.
`schema_source.json` records its archive and source hashes.

The supplied SDK's `LuMoSDKClient.py` subscribes to TCP 6868 using a ZeroMQ
SUB socket and parses each message as `LusterFrameData.Frame`. Independent
`markers`, `rigidBodys`, `skeletons`, `customSkeleton` and `markerSet` are
decoded separately. FZMotion hands are `customSkeleton` entries with `Type=1`;
their `customSkeletonBones` carry poses, parent IDs, confidence and angles.
This is the stream documented in the supplied hand manual, rather than a
physical robot HandSDK feedback source. Capture also retains every original
payload with receipt timestamps in `mocap_packets.bin`.

The descriptor is generated with:

```bash
protoc --proto_path=vendor/hdx/fzmotion --descriptor_set_out=vendor/hdx/fzmotion/LusterFrameStruct.desc vendor/hdx/fzmotion/LusterFrameStruct.proto
```

Normal use does not require `protoc`. The loader uses a private descriptor
pool and the public Protobuf dynamic-message API, so it can run with modern
Protobuf without importing the SDK's old generated Python module or native
DLL/so files. Source clock values are preserved; their units are not assumed.
Enable scatter markers, rigid bodies and custom skeletons/hands in FZMotion's
transmission panel. Match `--skeleton-space world/local` to its world/local
bone setting; capture records this choice but never changes the server.
