这是一个非常好的问题。数据采集往往是深度学习项目中最耗时的一环。

如果你的时间紧迫，我建议**优先考虑开源数据集**；如果你想追求**完全契合你项目设定（如特定的游戏场景、特定的分辨率）**，那么**自己从 Unity 导出**是最佳选择。

我为你整理了两条路：

-----

### 方案一：使用现成的开源数据集 (最快上手)

如果不想折腾 Unity，以下数据集包含了 RGB + Depth + Normal + Motion Vectors (Optical Flow)，非常适合你的任务：

1.  **MPI Sintel Dataset (强烈推荐)**

      * **特点：** 这是一个开源动画短片，包含极其丰富的 Pass 层。
      * **包含：** `Clean Pass` (无特效 RGB), `Final Pass` (完整特效), `Depth`, `Albedo`, `Normal` (法线), `Flow` (光流/运动矢量)。
      * **适用性：** 几乎是图像复原和光流估计领域的“标准答案”。
      * **获取：** 搜索 "MPI Sintel Dataset"。

2.  **Hypersim**

      * **特点：** 逼真的室内场景（像建筑漫游）。
      * **包含：** 几何信息非常完美（Diff, Nor, Dep）。
      * **缺点：** 很多场景是静态的，运动矢量可能主要是相机的移动。

3.  **TartanAir**

      * **特点：** 无人机视角的模拟环境（Unity 制作的）。
      * **优势：** 包含大量不同的环境（城市、森林、工厂），且有左右双目数据（对VR很有用）。

**建议：** 先下载 **MPI Sintel** 的一个小片段（比如 `Alley_1`），跑通你的 PyTorch Dataloader，这样你今晚就能开始写模型代码。

-----

### 方案二：从 Unity 编写脚本导出 (最专业，适合大作业)

如果你想在答辩时展示：“这是我在 Unity 里搭建的场景，实时采集的数据”，请使用此方案。

我们需要解决的核心问题是：**同步录制**。你不能截图一次，然后再渲染法线再截图，那样时间会对不上。我们需要在同一帧（Frame）把所有数据写入硬盘。

你需要两个东西：一个 **C\# 采集脚本** 和一个 **用于渲染法线的 Shader**。

#### 1\. 准备 Shader (用于获取法线和运动矢量)

在 Unity 项目中创建一个新的 Shader，命名为 `SceneDataDecoder.shader`。这个 Shader 的作用是把原本不可见的“法线”和“运动”渲染成可见的颜色。

*(注：Unity 自带 Motion Vector pass，但很难直接保存为图片。这里我们简化处理，推荐先只导出 RGB + Normal + Depth。Motion Vector 可以用 PyTorch 里的光流网络 RAFT 补算，或者使用 Sintel 数据集。如果一定要 Unity 的 MV，需要更复杂的 Compute Shader)*。

**简单的世界空间法线 Shader:**

```glsl
Shader "Custom/WorldNormal"
{
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            struct v2f {
                float4 pos : SV_POSITION;
                float3 worldNormal : TEXCOORD0;
            };

            v2f vert (appdata_base v) {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.worldNormal = UnityObjectToWorldNormal(v.normal);
                return o;
            }

            fixed4 frag (v2f i) : SV_Target {
                // 将法线从 [-1, 1] 映射到 [0, 1]
                return fixed4(i.worldNormal * 0.5 + 0.5, 1);
            }
            ENDCG
        }
    }
}
```

#### 2\. C\# 采集脚本 (Recorder.cs)

将此脚本挂载到你的 **Main Camera** 上。

  * 它会在按下 `R` 键后开始录制。
  * 它使用 **Replacement Shader** 技术，在不改变场景材质的情况下，强制把所有物体渲染成法线颜色。

<!-- end list -->

```csharp
using UnityEngine;
using System.IO;

public class DatasetRecorder : MonoBehaviour
{
    [Header("Settings")]
    public string saveFolder = "E:/UnityDataset/Sequence01/";
    public int frameRate = 30;
    public bool isRecording = false;

    [Header("Shaders")]
    public Shader normalShader; // 把上面的 Shader 拖进来

    private Camera cam;
    private Camera helperCam; // 用于渲染法线的辅助摄像机
    private int frameCount = 0;

    void Start()
    {
        cam = GetComponent<Camera>();
        Time.captureFramerate = frameRate; // 锁定游戏帧率，保证录制时间准确
        
        // 创建保存目录
        Directory.CreateDirectory(saveFolder + "rgb");
        Directory.CreateDirectory(saveFolder + "normal");
        Directory.CreateDirectory(saveFolder + "depth");
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.R))
        {
            isRecording = !isRecording;
            Debug.Log(isRecording ? "开始录制..." : "停止录制");
        }
    }

    // 在每一帧渲染完后调用
    void OnPostRender()
    {
        if (!isRecording) return;

        frameCount++;
        string filename = $"frame_{frameCount:D5}"; // frame_00001

        // -------------------------
        // 1. 保存 RGB (直接抓取屏幕)
        // -------------------------
        CaptureScreen(Path.Combine(saveFolder, "rgb", filename + ".png"));

        // -------------------------
        // 2. 保存 Depth (深度)
        // -------------------------
        // 这是一个比较 hack 的方法，直接从 Shader 全局变量取往往不够
        // 建议：大作业如果想省事，直接用下面的法线逻辑，
        // 再写一个把 output = i.depth 的 Shader 专门渲染深度图。
        
        // -------------------------
        // 3. 保存 Normal (法线)
        // -------------------------
        CaptureWithReplacementShader(normalShader, Path.Combine(saveFolder, "normal", filename + ".png"));
    }

    void CaptureScreen(string path)
    {
        // 创建纹理容器
        Texture2D screenShot = new Texture2D(Screen.width, Screen.height, TextureFormat.RGB24, false);
        screenShot.ReadPixels(new Rect(0, 0, Screen.width, Screen.height), 0, 0);
        screenShot.Apply();
        
        byte[] bytes = screenShot.EncodeToPNG();
        File.WriteAllBytes(path, bytes);
        Destroy(screenShot);
    }

    void CaptureWithReplacementShader(Shader replaceShader, string path)
    {
        // 动态创建一个临时摄像机来渲染法线，保证不影响主画面
        if (helperCam == null)
        {
            GameObject go = new GameObject("HelperCam");
            helperCam = go.AddComponent<Camera>();
            helperCam.CopyFrom(cam);
            helperCam.enabled = false; // 不需要它每帧自动渲染
        }

        // 同步位置
        helperCam.transform.position = cam.transform.position;
        helperCam.transform.rotation = cam.transform.rotation;

        // 渲染到 RenderTexture
        RenderTexture rt = RenderTexture.GetTemporary(Screen.width, Screen.height, 24);
        helperCam.targetTexture = rt;
        
        // 核心：使用替换 Shader 渲染
        helperCam.RenderWithShader(replaceShader, "");

        // 读出来
        RenderTexture.active = rt;
        Texture2D tex = new Texture2D(rt.width, rt.height, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0);
        tex.Apply();

        // 保存
        byte[] bytes = tex.EncodeToPNG();
        File.WriteAllBytes(path, bytes);

        // 清理
        helperCam.targetTexture = null;
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rt);
        Destroy(tex);
    }
}
```

#### 3\. 关于运动矢量 (Motion Vectors) 的特别说明

从 Unity 完美导出 Motion Vectors 比较麻烦，因为它是 `RGHalf` 格式（负数、小数），保存成 PNG 会丢失精度变废。

对于大作业，我建议你采取\*\*“偷懒”但有效\*\*的策略：

1.  **策略 A (推荐):** 不要从 Unity 导 MV。只导 RGB。在 Python 训练前，使用 **RAFT (Optical Flow Model)** 预处理一遍你的 RGB 数据集，生成光流文件（`.flo` 或 `.npy`）。这在学术界完全可以接受，而且 RAFT 生成的流通常比游戏引擎自带的更平滑，适合作为 Ground Truth。
2.  **策略 B:** 如果必须从 Unity 导，你需要把 `RenderTexture` 的格式设为 `DefaultHDR`，并且使用 `Texture2D.EncodeToEXR()` 保存为 **.exr** 格式（而不是 png）。

### 总结下一步

1.  如果你想今晚就开始写 Python 代码：去下载 **MPI Sintel Dataset**。
2.  如果你想明天开始录制自己的游戏画面：
      * 复制上面的 C\# 代码到 Unity。
      * 创建一个简单的 Shader。
      * 找一个免费的 Unity 场景资源（Asset Store 上很多）。
      * 按 R 键录制 1000 帧。
      * **Motion Vector** 建议后续用 Python 生成，避开 Unity 的 EXR 导出坑。