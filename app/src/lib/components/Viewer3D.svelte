<script lang="ts">
  import { onMount } from 'svelte';
  import * as THREE from 'three';
  import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
  import { MotionData, SIDE_COLOURS, edgeSide, sideOf } from '$lib/motion';

  let {
    data,
    frame,
    selected,
    agentJoints,
    modelLabel,
  }: {
    data: MotionData;
    frame: number;
    selected: Set<string>;
    agentJoints: Set<string>;
    modelLabel: string;
  } = $props();

  let host: HTMLDivElement;
  let render = () => {};
  let update = () => {};
  let resetView = () => {};
  let updateTrails = () => {};

  onMount(() => {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setPixelRatio(window.devicePixelRatio || 1);
    renderer.setClearColor(new THREE.Color('#2f3337'));
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 100);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    controls.addEventListener('change', () => render());

    scene.add(new THREE.HemisphereLight(0xf2f3ee, 0x2f3337, 2.2));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(1.5, 2.5, 3);
    scene.add(key);

    // Hip-origin axes: x right, y up, z toward camera. No floor: the file has no ground plane.
    const axes = new THREE.Group();
    const axisMaterial = new THREE.LineBasicMaterial({ color: 0xc9ccc6, transparent: true, opacity: 0.35 });
    for (const dir of [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)]) {
      const geometry = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), dir.multiplyScalar(0.2)]);
      axes.add(new THREE.Line(geometry, axisMaterial));
    }
    scene.add(axes);

    const materials = Object.fromEntries(
      (['left', 'right', 'centre'] as const).map((side) => [
        side,
        new THREE.MeshStandardMaterial({ color: SIDE_COLOURS[side], roughness: 0.55, metalness: 0.05 }),
      ])
    );
    const jointGeometry = new THREE.SphereGeometry(0.028, 20, 14);
    const boneGeometry = new THREE.CylinderGeometry(0.014, 0.014, 1, 12);
    const ringGeometry = new THREE.SphereGeometry(0.055, 18, 12);
    const selectedMaterial = new THREE.MeshBasicMaterial({ color: 0xf2f3ee, wireframe: true, transparent: true, opacity: 0.6 });
    const agentMaterial = new THREE.MeshBasicMaterial({ color: 0xe8c547, wireframe: true });

    const jointMeshes = data.joints.map((joint) => {
      const mesh = new THREE.Mesh(jointGeometry, materials[sideOf(joint)]);
      scene.add(mesh);
      return mesh;
    });
    const boneMeshes = data.edges.map(([a, b]) => {
      const mesh = new THREE.Mesh(boneGeometry, materials[edgeSide(data.joints[a], data.joints[b])]);
      scene.add(mesh);
      return mesh;
    });
    const selectedRings = data.joints.map(() => {
      const mesh = new THREE.Mesh(ringGeometry, selectedMaterial);
      scene.add(mesh);
      return mesh;
    });
    const agentRings = data.joints.map(() => {
      const mesh = new THREE.Mesh(ringGeometry, agentMaterial);
      mesh.scale.setScalar(1.35);
      scene.add(mesh);
      return mesh;
    });
    const trails = new THREE.Group();
    scene.add(trails);

    // Frame the body over the whole clip: the 5th-95th percentile box of every coordinate,
    // so a few wild frames don't shrink the figure.
    const centre = new THREE.Vector3();
    const halfSize = new THREE.Vector3(0.5, 0.9, 0.5);
    {
      const axes: number[][] = [[], [], []];
      for (let i = 0; i < data.pos.length; i += 3) {
        if (Number.isNaN(data.pos[i])) continue;
        axes[0].push(data.pos[i]);
        axes[1].push(data.pos[i + 1]);
        axes[2].push(data.pos[i + 2]);
      }
      if (axes[0].length) {
        const pct = (values: number[], q: number) => values[Math.min(values.length - 1, Math.floor(values.length * q))];
        axes.forEach((values, k) => {
          values.sort((a, b) => a - b);
          const lo = pct(values, 0.05);
          const hi = pct(values, 0.95);
          centre.setComponent(k, (lo + hi) / 2);
          halfSize.setComponent(k, Math.max(0.15, (hi - lo) / 2));
        });
      }
    }

    resetView = () => {
      controls.target.copy(centre);
      const tanV = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      const tanH = tanV * camera.aspect;
      // Fit the box's height and width with a margin, standing back from its front face.
      const distance = Math.max(halfSize.y / tanV, halfSize.x / tanH) * 1.3 + halfSize.z;
      camera.position.set(centre.x, centre.y, centre.z + distance); // the camera's own viewpoint (+z)
      camera.up.set(0, 1, 0);
      controls.update();
      render();
    };

    const up = new THREE.Vector3(0, 1, 0);
    update = () => {
      const points = data.joints.map((_, j) => data.position(frame, j));
      points.forEach((p, j) => {
        const visible = !!p;
        jointMeshes[j].visible = visible;
        selectedRings[j].visible = visible && selected.has(data.joints[j]);
        agentRings[j].visible = visible && agentJoints.has(data.joints[j]);
        if (p) {
          jointMeshes[j].position.set(...p);
          selectedRings[j].position.set(...p);
          agentRings[j].position.set(...p);
        }
      });
      data.edges.forEach(([a, b], k) => {
        const pa = points[a];
        const pb = points[b];
        const mesh = boneMeshes[k];
        mesh.visible = !!(pa && pb);
        if (!pa || !pb) return;
        const va = new THREE.Vector3(...pa);
        const vb = new THREE.Vector3(...pb);
        const dir = vb.clone().sub(va);
        mesh.position.copy(va).add(vb).multiplyScalar(0.5);
        mesh.scale.set(1, Math.max(dir.length(), 1e-4), 1);
        mesh.quaternion.setFromUnitVectors(up, dir.normalize());
      });
      render();
    };

    // Whole-clip trajectories of selected joints: a chronophotograph trace in 3D.
    updateTrails = () => {
      trails.clear();
      for (const joint of selected) {
        const j = data.joints.indexOf(joint);
        if (j < 0) continue;
        let run: THREE.Vector3[] = [];
        const flush = () => {
          if (run.length > 1) {
            const material = new THREE.LineBasicMaterial({ color: SIDE_COLOURS[sideOf(joint)], transparent: true, opacity: 0.45 });
            trails.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(run), material));
          }
          run = [];
        };
        for (let f = 0; f < data.frames; f++) {
          const p = data.position(f, j);
          if (p) run.push(new THREE.Vector3(...p));
          else flush();
        }
        flush();
      }
      render();
    };

    render = () => renderer.render(scene, camera);

    const resize = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = host;
      if (!w || !h) return;
      renderer.setSize(w, h);
      const first = camera.aspect === 1 && w !== h;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      if (first) resetView();
      else render();
    });
    resize.observe(host);
    resetView();
    update();
    updateTrails();

    return () => {
      resize.disconnect();
      controls.dispose();
      renderer.dispose();
      host.removeChild(renderer.domElement);
    };
  });

  $effect(() => {
    void frame; void agentJoints;
    update();
  });

  $effect(() => {
    void selected;
    updateTrails();
    update();
  });
</script>

<div class="pane">
  <div class="host" bind:this={host}></div>
  {#if !data.has3d}
    <div class="empty">
      <h2>No 3D model connected</h2>
      <p class="muted">
        The joints on the left come from the 2D detector. When your 3D model is plugged in, process the clip again
        and the skeleton appears here.
      </p>
    </div>
  {:else}
    <div class="controls">
      <button onclick={() => resetView()}>Reset to camera view</button>
      <span class="dim">Drag to rotate, scroll to zoom</span>
    </div>
    <span class="model dim">{modelLabel}</span>
  {/if}
</div>

<style>
  .pane { position: relative; background: var(--plate-deep); overflow: hidden; min-height: 0; }
  .host { position: absolute; inset: 0; }
  .host :global(canvas) { display: block; cursor: grab; }
  .host :global(canvas:active) { cursor: grabbing; }
  .empty { position: absolute; inset: 0; display: grid; align-content: center; padding: 3rem; max-width: 30rem; }
  .empty h2 { font-size: var(--step-2); font-weight: 600; margin: 0 0 0.75rem; letter-spacing: -0.015em; }
  .empty p { margin: 0; }
  .controls {
    position: absolute;
    left: 0.75rem;
    bottom: 0.75rem;
    display: flex;
    gap: 0.75rem;
    align-items: center;
    font-size: var(--step--1);
  }
  .controls button { background: rgba(47, 51, 55, 0.85); padding: 0.3rem 0.65rem; }
  .model { position: absolute; right: 0.9rem; top: 0.7rem; font-size: var(--step--1); }
</style>
