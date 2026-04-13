<template>
  <aside class="bg-white border-l flex flex-col overflow-hidden transition-all duration-200" :class="collapsed ? 'w-12' : 'w-72'">
    <div class="p-4 border-b flex items-center justify-between">
      <h2 v-if="!collapsed" class="text-sm font-semibold text-gray-700">Configuration</h2>
      <button
        @click="toggle"
        class="text-gray-500 hover:bg-gray-100 rounded px-2 py-1"
        :title="collapsed ? 'Expand sidebar' : 'Collapse sidebar'"
      >
        {{ collapsed ? '◀' : '▶' }}
      </button>
    </div>

    <div v-show="!collapsed" class="flex-1 overflow-y-auto p-3">
      <div v-if="!selectedImage" class="text-center text-gray-400 text-sm py-8">
        Select an image to configure settings
      </div>
<div v-else class="space-y-4">
    <div class="space-y-3">
      <h3 class="text-xs font-semibold text-gray-500 uppercase">Basic</h3>

        <label class="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            :checked="localSettings.auto_k"
            @change="updateSetting('auto_k', ($event.target as HTMLInputElement).checked)"
            class="rounded"
          />
          <TooltipLabel :text="tooltips.auto_k">Auto K</TooltipLabel>
        </label>

        <div v-if="localSettings.auto_k" class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.auto_max_objects">
              <label>Auto Max Objects</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.auto_max_objects }}</span>
          </div>
        <input
          type="range"
          :value="localSettings.auto_max_objects"
          @input="updateSetting('auto_max_objects', Number(($event.target as HTMLInputElement).value))"
          min="1"
          max="100"
          class="w-full"
        />
      </div>

        <template v-else>
          <div class="space-y-1">
            <div class="flex justify-between text-sm">
              <TooltipLabel :text="tooltips.min_objects">
                <label>Min Objects</label>
              </TooltipLabel>
              <span class="text-gray-500">{{ localSettings.min_objects }}</span>
            </div>
          <input
            type="range"
            :value="localSettings.min_objects"
            @input="updateSetting('min_objects', Number(($event.target as HTMLInputElement).value))"
            min="1"
            max="100"
            class="w-full"
          />
        </div>

          <div class="space-y-1">
            <div class="flex justify-between text-sm">
              <TooltipLabel :text="tooltips.max_objects">
                <label>Max Objects</label>
              </TooltipLabel>
              <span class="text-gray-500">{{ localSettings.max_objects }}</span>
            </div>
          <input
            type="range"
            :value="localSettings.max_objects"
            @input="updateSetting('max_objects', Number(($event.target as HTMLInputElement).value))"
            :min="localSettings.min_objects"
            max="100"
            class="w-full"
          />
        </div>
      </template>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.merge_threshold">
              <label>Merge Threshold</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.merge_threshold.toFixed(2) }}</span>
          </div>
        <input
          type="range"
          :value="localSettings.merge_threshold"
          @input="updateSetting('merge_threshold', Number(($event.target as HTMLInputElement).value))"
          min="0"
          max="1"
          step="0.01"
          class="w-full"
        />
      </div>

        <label class="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            :checked="localSettings.absorb_isolated_islands"
            @change="updateSetting('absorb_isolated_islands', ($event.target as HTMLInputElement).checked)"
            class="rounded"
          />
          <TooltipLabel :text="tooltips.absorb_isolated_islands">Absorb Isolated Islands</TooltipLabel>
        </label>

        <div v-if="localSettings.absorb_isolated_islands" class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.min_island_ratio">
              <label>Min Island Ratio</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.min_island_ratio.toFixed(3) }}</span>
          </div>
        <input
          type="range"
          :value="localSettings.min_island_ratio"
          @input="updateSetting('min_island_ratio', Number(($event.target as HTMLInputElement).value))"
          min="0"
          max="0.1"
          step="0.001"
  class="w-full"
  />
  </div>

  <div class="space-y-1">
  <div class="flex justify-between text-sm">
  <TooltipLabel :text="tooltips.wormhole_threshold">
    <label>Wormhole Threshold</label>
  </TooltipLabel>
  <span class="text-gray-500">{{ localSettings.wormhole_threshold.toFixed(2) }}</span>
  </div>
  <input
  type="range"
  :value="localSettings.wormhole_threshold"
  @input="updateSetting('wormhole_threshold', Number(($event.target as HTMLInputElement).value))"
  min="0"
  max="1"
  step="0.01"
  class="w-full"
  />
  </div>

  <label class="flex items-center gap-2 text-sm">
  <input
  type="checkbox"
  :checked="localSettings.merge_use_diffusion"
  @change="updateSetting('merge_use_diffusion', ($event.target as HTMLInputElement).checked)"
  class="rounded"
  />
  <TooltipLabel :text="tooltips.merge_use_diffusion">Use Diffusion Merge</TooltipLabel>
  </label>

  <div v-if="localSettings.merge_use_diffusion" class="space-y-3 pl-2 border-l-2 border-gray-200">
  <div class="space-y-1">
  <div class="flex justify-between text-sm">
  <TooltipLabel :text="tooltips.merge_diffusion_threshold">
    <label>Diffusion Threshold</label>
  </TooltipLabel>
  <span class="text-gray-500">{{ localSettings.merge_diffusion_threshold.toFixed(2) }}</span>
  </div>
  <input
  type="range"
  :value="localSettings.merge_diffusion_threshold"
  @input="updateSetting('merge_diffusion_threshold', Number(($event.target as HTMLInputElement).value))"
  min="0"
  max="1"
  step="0.01"
  class="w-full"
  />
  </div>

  <div class="space-y-1">
  <div class="flex justify-between text-sm">
  <TooltipLabel :text="tooltips.merge_diffusion_cosine_floor">
    <label>Diffusion Cosine Floor</label>
  </TooltipLabel>
  <span class="text-gray-500">{{ localSettings.merge_diffusion_cosine_floor.toFixed(2) }}</span>
  </div>
  <input
  type="range"
  :value="localSettings.merge_diffusion_cosine_floor"
  @input="updateSetting('merge_diffusion_cosine_floor', Number(($event.target as HTMLInputElement).value))"
  min="0"
  max="1"
  step="0.01"
  class="w-full"
  />
  </div>

  <div class="space-y-1">
  <TooltipLabel :text="tooltips.merge_diffusion_t">
  <label class="text-sm">Diffusion T</label>
  </TooltipLabel>
  <input
  type="number"
  :value="localSettings.merge_diffusion_t"
  @input="updateSetting('merge_diffusion_t', Number(($event.target as HTMLInputElement).value))"
  min="1"
  max="10"
  step="1"
  class="w-full border rounded px-2 py-1 text-sm"
  />
  </div>

  <div class="space-y-1">
  <div class="flex justify-between text-sm">
  <TooltipLabel :text="tooltips.merge_diffusion_eig_floor">
    <label>Diffusion Eig Floor</label>
  </TooltipLabel>
  <span class="text-gray-500">{{ localSettings.merge_diffusion_eig_floor.toFixed(3) }}</span>
  </div>
  <input
  type="range"
  :value="localSettings.merge_diffusion_eig_floor"
  @input="updateSetting('merge_diffusion_eig_floor', Number(($event.target as HTMLInputElement).value))"
  min="0"
  max="0.1"
  step="0.001"
  class="w-full"
  />
  </div>
      </div>
    </div>

    <div class="space-y-3 border-t pt-3">
      <h3 class="text-xs font-semibold text-gray-500 uppercase">Refinement</h3>

      <label class="flex items-center gap-2 text-sm">
        <input
          type="checkbox"
          :checked="localSettings.refine_boundaries"
          @change="updateSetting('refine_boundaries', ($event.target as HTMLInputElement).checked)"
          class="rounded"
        />
        <TooltipLabel :text="tooltips.refine_boundaries">Refine Boundaries</TooltipLabel>
      </label>

      <div v-if="localSettings.refine_boundaries" class="space-y-3 pl-2 border-l-2 border-gray-200">
        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_max_iters">
              <label>Max Iterations</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_max_iters }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_max_iters"
            @input="updateSetting('wave_max_iters', Number(($event.target as HTMLInputElement).value))"
            min="1"
            max="100"
            step="1"
            class="w-full"
          />
        </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_entry_threshold">
              <label>Entry Threshold</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_entry_threshold.toFixed(1) }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_entry_threshold"
            @input="updateSetting('wave_entry_threshold', Number(($event.target as HTMLInputElement).value))"
            min="0.1"
            max="10"
            step="0.1"
            class="w-full"
          />
        </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_min_core_pixels">
              <label>Min Core Pixels</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_min_core_pixels }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_min_core_pixels"
            @input="updateSetting('wave_min_core_pixels', Number(($event.target as HTMLInputElement).value))"
            min="10"
            max="500"
            step="10"
            class="w-full"
          />
        </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_min_segment_pixels">
              <label>Min Segment Pixels</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_min_segment_pixels }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_min_segment_pixels"
            @input="updateSetting('wave_min_segment_pixels', Number(($event.target as HTMLInputElement).value))"
            min="10"
            max="1000"
            step="10"
            class="w-full"
          />
        </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_erosion_radius">
              <label>Erosion Radius</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_erosion_radius }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_erosion_radius"
            @input="updateSetting('wave_erosion_radius', Number(($event.target as HTMLInputElement).value))"
            min="1"
            max="32"
            step="1"
            class="w-full"
          />
        </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_compactness_threshold">
              <label>Compactness Threshold</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_compactness_threshold.toFixed(2) }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_compactness_threshold"
            @input="updateSetting('wave_compactness_threshold', Number(($event.target as HTMLInputElement).value))"
            min="0.01"
            max="0.5"
            step="0.01"
            class="w-full"
          />
        </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_sdf_smooth_radius">
              <label>SDF Smooth Radius</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_sdf_smooth_radius }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_sdf_smooth_radius"
            @input="updateSetting('wave_sdf_smooth_radius', Number(($event.target as HTMLInputElement).value))"
            min="1"
            max="200"
            step="1"
            class="w-full"
          />
        </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_elastic_alpha">
              <label>Elastic Alpha</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_elastic_alpha.toFixed(2) }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_elastic_alpha"
            @input="updateSetting('wave_elastic_alpha', Number(($event.target as HTMLInputElement).value))"
            min="0"
            max="1"
            step="0.05"
            class="w-full"
          />
        </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.wave_edge_protection">
              <label>Edge Protection</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.wave_edge_protection.toFixed(1) }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.wave_edge_protection"
            @input="updateSetting('wave_edge_protection', Number(($event.target as HTMLInputElement).value))"
            min="0"
            max="50"
            step="0.5"
            class="w-full"
          />
        </div>
      </div>
    </div>

    <div class="space-y-3 border-t pt-3">
      <button
        @click="toggleAdvancedCollapse"
        class="w-full flex items-center justify-between text-xs font-semibold text-gray-500 uppercase hover:text-gray-700"
      >
        <span>Advanced</span>
        <span class="text-gray-400">{{ advancedCollapsed ? '▶' : '▼' }}</span>
      </button>

      <div v-show="!advancedCollapsed" class="space-y-3">
    <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.patch_size">
              <label>Patch Size</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.patch_size }}</span>
          </div>
            <input
              type="range"
              :value="localSettings.patch_size"
              @input="updateSetting('patch_size', Number(($event.target as HTMLInputElement).value))"
              min="1"
              max="50"
              class="w-full"
            />
</div>

        <div class="space-y-1">
          <TooltipLabel :text="tooltips.dino_model">
            <label class="text-sm">DINO Model</label>
          </TooltipLabel>
            <select
              :value="localSettings.dino_model"
              @change="updateSetting('dino_model', ($event.target as HTMLSelectElement).value)"
              class="w-full border rounded px-2 py-1 text-sm"
            >
              <option value="dinov2_vits14_reg">dinov2_vits14_reg</option>
              <option value="dinov2_vitb14_reg">dinov2_vitb14_reg</option>
              <option value="dinov2_vitl14_reg">dinov2_vitl14_reg</option>
              <option value="dinov2_vitg14_reg">dinov2_vitg14_reg</option>
    </select>
  </div>

        <div class="space-y-1">
          <TooltipLabel :text="tooltips.dino_max_dim">
            <label class="text-sm">DINO Max Dim</label>
          </TooltipLabel>
          <input
              type="number"
              :value="localSettings.dino_max_dim"
              @input="updateSetting('dino_max_dim', Number(($event.target as HTMLInputElement).value))"
              min="256"
              max="4096"
              step="64"
              class="w-full border rounded px-2 py-1 text-sm"
            />
<p class="text-xs text-gray-400">Max image dimension for DINOv2.</p>
  </div>

  <div class="space-y-1">
          <TooltipLabel :text="tooltips.pde_max_dim">
            <label class="text-sm">PDE Max Dim</label>
          </TooltipLabel>
          <input
              type="number"
              :value="localSettings.pde_max_dim"
              @input="updateSetting('pde_max_dim', Number(($event.target as HTMLInputElement).value))"
              min="256"
              max="4096"
              step="64"
              class="w-full border rounded px-2 py-1 text-sm"
            />
            <p class="text-xs text-gray-400">Max dimension for PDE optimization.</p>
          </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.pde_rgb_weight">
              <label>PDE RGB Weight</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.pde_rgb_weight.toFixed(1) }}</span>
          </div>
            <input
              type="range"
              :value="localSettings.pde_rgb_weight"
              @input="updateSetting('pde_rgb_weight', Number(($event.target as HTMLInputElement).value))"
              min="0"
              max="100"
              step="1"
              class="w-full"
            />
          </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.pde_color_weight">
              <label>PDE Color Weight</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.pde_color_weight.toFixed(1) }}</span>
          </div>
            <input
              type="range"
              :value="localSettings.pde_color_weight"
              @input="updateSetting('pde_color_weight', Number(($event.target as HTMLInputElement).value))"
              min="0"
              max="100"
              step="1"
              class="w-full"
            />
          </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.pde_sem_floor">
              <label>PDE Sem Floor</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.pde_sem_floor.toFixed(3) }}</span>
          </div>
            <input
              type="range"
              :value="localSettings.pde_sem_floor"
@input="updateSetting('pde_sem_floor', Number(($event.target as HTMLInputElement).value))"
          min="0"
          max="0.1"
          step="0.001"
          class="w-full"
        />
      </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.pde_wall_weight">
              <label>PDE Wall Weight</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.pde_wall_weight.toFixed(1) }}</span>
          </div>
        <input
          type="range"
          :value="localSettings.pde_wall_weight"
          @input="updateSetting('pde_wall_weight', Number(($event.target as HTMLInputElement).value))"
          min="0"
          max="50"
          step="0.5"
          class="w-full"
        />
      </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.pde_edge_spike_threshold">
              <label>PDE Edge Spike Threshold</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.pde_edge_spike_threshold.toFixed(1) }}</span>
          </div>
        <input
          type="range"
          :value="localSettings.pde_edge_spike_threshold"
          @input="updateSetting('pde_edge_spike_threshold', Number(($event.target as HTMLInputElement).value))"
          min="0.5"
          max="5.0"
          step="0.1"
          class="w-full"
        />
      </div>

        <label class="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            :checked="localSettings.use_guided_filtering"
            @change="updateSetting('use_guided_filtering', ($event.target as HTMLInputElement).checked)"
            class="rounded"
          />
          <TooltipLabel :text="tooltips.use_guided_filtering">Use Guided Filtering</TooltipLabel>
        </label>

        <div v-if="localSettings.use_guided_filtering" class="space-y-3 pl-2 border-l-2 border-gray-200">
          <div class="space-y-1">
            <div class="flex justify-between text-sm">
              <TooltipLabel :text="tooltips.gf_radius">
                <label>GF Radius</label>
              </TooltipLabel>
              <span class="text-gray-500">{{ localSettings.gf_radius }}</span>
            </div>
              <input
                type="range"
                :value="localSettings.gf_radius"
                @input="updateSetting('gf_radius', Number(($event.target as HTMLInputElement).value))"
                min="1"
                max="50"
                class="w-full"
              />
            </div>

          <div class="space-y-1">
            <div class="flex justify-between text-sm">
              <TooltipLabel :text="tooltips.gf_eps">
                <label>GF Epsilon</label>
              </TooltipLabel>
              <span class="text-gray-500">{{ localSettings.gf_eps.toExponential(1) }}</span>
            </div>
            <input
              type="number"
              :value="localSettings.gf_eps"
              @input="updateSetting('gf_eps', Number(($event.target as HTMLInputElement).value))"
              min="0.000001"
              max="0.01"
              step="0.000001"
              class="w-full border rounded px-2 py-1 text-sm"
            />
  </div>
  </div>

  <label class="flex items-center gap-2 text-sm">
  <input
  type="checkbox"
  :checked="localSettings.eigengap_stability_check"
  @change="updateSetting('eigengap_stability_check', ($event.target as HTMLInputElement).checked)"
  class="rounded"
  />
  <TooltipLabel :text="tooltips.eigengap_stability_check">Eigengap Stability Check</TooltipLabel>
  </label>

  <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.eigengap_stability_threshold">
              <label>Stability Threshold</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.eigengap_stability_threshold.toFixed(2) }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.eigengap_stability_threshold"
            @input="updateSetting('eigengap_stability_threshold', Number(($event.target as HTMLInputElement).value))"
            min="0"
            max="1"
            step="0.05"
  class="w-full"
  />
  </div>

  <div class="space-y-1">
  <div class="flex justify-between text-sm">
  <TooltipLabel :text="tooltips.centroid_collision_threshold">
    <label>Centroid Collision Threshold</label>
  </TooltipLabel>
  <span class="text-gray-500">{{ localSettings.centroid_collision_threshold.toFixed(2) }}</span>
  </div>
  <input
  type="range"
  :value="localSettings.centroid_collision_threshold"
  @input="updateSetting('centroid_collision_threshold', Number(($event.target as HTMLInputElement).value))"
  min="0.5"
  max="1.0"
  step="0.01"
  class="w-full"
  />
  </div>

        <div class="space-y-1">
          <div class="flex justify-between text-sm">
            <TooltipLabel :text="tooltips.boundary_smoothness">
              <label>Boundary Smoothness</label>
            </TooltipLabel>
            <span class="text-gray-500">{{ localSettings.boundary_smoothness }}</span>
          </div>
          <input
            type="range"
            :value="localSettings.boundary_smoothness"
            @input="updateSetting('boundary_smoothness', Number(($event.target as HTMLInputElement).value))"
            min="1"
            max="11"
            step="2"
            class="w-full"
          />
        </div>
      </div>
    </div>

    <button
          @click="resetToDefaults"
          class="w-full px-3 py-1 text-sm border rounded hover:bg-gray-50"
        >
          Reset to Defaults
        </button>

        <div class="space-y-3 border-t pt-3">
          <h3 class="text-xs font-semibold text-gray-500 uppercase">UI Preferences</h3>

          <div class="space-y-1">
            <label class="text-sm">Bbox Threshold</label>
            <input
              type="number"
              :value="bboxThreshold"
              @input="setBboxThreshold(Number(($event.target as HTMLInputElement).value))"
              min="-1"
              class="w-full border rounded px-2 py-1 text-sm"
            />
            <p class="text-xs text-gray-400">Max segments to show bboxes. -1 = no limit.</p>
          </div>
        </div>
      </div>
    </div>
  </aside>
</template>

<script setup lang="ts">
import { ref, watch, onMounted } from 'vue'
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'
import type { SegmentationSettings } from '@/types'
import TooltipLabel from './TooltipLabel.vue'

const store = useProjectStore()
const { selectedImage } = storeToRefs(store)
const { setConfigSectionCollapsed, bboxThreshold, setBboxThreshold } = store

const collapsed = ref(localStorage.getItem('segprob_configSectionCollapsed') === 'true')
const advancedCollapsed = ref(localStorage.getItem('segprob_advancedSectionCollapsed') !== 'false')

const tooltips: Record<string, string> = {
  auto_k: 'Automatically select the number of segments using the eigengap heuristic.',
  auto_max_objects: 'Upper bound for auto K mode. Cap lower (10-15) for simple scenes to avoid over-segmentation.',
  min_objects: 'Minimum number of segments in manual K mode.',
  max_objects: 'Maximum number of segments in manual K mode.',
  merge_threshold: 'Cosine similarity for merging adjacent segments. Lower (0.7-0.85) when objects are over-split.',
  absorb_isolated_islands: 'Merge small isolated regions into their dominant neighbor.',
  min_island_ratio: 'Minimum region size as fraction of total pixels. 0.005 = 0.5%. Lower for scenes with small valid objects.',
  patch_size: 'ViT patch size in pixels. Default 14 should not be changed for DINOv2 models.',
  dino_model: 'DINOv2 model variant. Larger models (vitl, vitg) need more VRAM but produce better features.',
  dino_max_dim: 'Maximum image dimension for DINO. Larger values preserve detail but use more memory. Try 2560 for small objects.',
  wormhole_threshold: 'Prune affinity graph edges below this similarity. Higher (0.70+) splits objects; lower (0.55-) merges distinct regions.',
  pde_max_dim: 'Resolution for PDE solve. Higher (1280-1536) improves boundary accuracy but increases compute time significantly.',
  pde_rgb_weight: 'Penalty for label flow across color edges. Higher = sharper boundaries on high-contrast scenes.',
  pde_color_weight: 'Weight for LAB color space edge detection in PDE refinement.',
  pde_sem_floor: 'Minimum semantic edge strength threshold for PDE boundary detection.',
  pde_wall_weight: 'Strength of adaptive boundary walls. Higher values create stronger barriers at sharp edges.',
  pde_edge_spike_threshold: 'Edge sharpness ratio to trigger hard boundary wall. Lower (1.5) = more walls; higher (3.0+) = only hard edges.',
  use_guided_filtering: 'Apply edge-aware smoothing after PDE to clean up boundary artifacts.',
  gf_radius: 'Guided filter spatial radius. Larger = smoother boundaries but may blur fine details.',
  gf_eps: 'Guided filter edge sensitivity. Smaller = responds more strongly to edges.',
  eigengap_stability_threshold: 'Minimum cluster separation score to accept K. Lower values (0.3-0.4) allow more segments; higher values (0.5-0.6) merge similar regions.',
  boundary_smoothness: 'Kernel size for boundary smoothing. Higher values produce smoother boundaries but may blur fine details. Odd numbers only.',
  refine_boundaries: 'Enable wavefront boundary refinement for complex shapes. Disabled by default - enable for objects with irregular boundaries.',
  wave_max_iters: 'Maximum iterations for wavefront contraction. Higher values refine more but take longer.',
  wave_entry_threshold: 'Lab distance threshold for releasing boundary pixels. Higher values preserve more of the original shape.',
  wave_min_core_pixels: 'Minimum pixels for a valid core region. Smaller values allow refinement on smaller segments.',
  wave_min_segment_pixels: 'Minimum segment size to refine. Segments below this are skipped.',
  wave_erosion_radius: 'Erosion kernel radius for core extraction. Larger values create more conservative cores.',
  wave_compactness_threshold: 'Minimum compactness (4πA/P²) to trigger refinement. Complex shapes (low compactness) are skipped.',
  wave_sdf_smooth_radius: 'Signed distance field smoothing kernel. Higher values smooth larger boundary irregularities.',
  wave_elastic_alpha: 'Blend between original and smoothed geometry. 0.0 = original, 1.0 = fully smoothed.',
    wave_edge_protection: 'Gradient-based edge protection multiplier. Higher values prevent contraction across sharp edges.',
    eigengap_stability_check: 'Enable stability verification for K estimation. Disable to skip the collision check and allow more segments.',
    centroid_collision_threshold: 'Maximum cosine similarity between cluster centroids before rejecting K. Higher (0.90+) allows similar clusters; lower (0.70-) forces separation.',
    merge_use_diffusion: 'Use diffusion distance as a second opinion for merging. Helps catch over-segmentation when cosine similarity is borderline.',
    merge_diffusion_threshold: 'Maximum diffusion distance to merge segments. Lower values (0.1-0.2) are conservative; higher (0.4-0.5) merge more aggressively.',
    merge_diffusion_cosine_floor: 'Minimum cosine similarity to consider diffusion merge. Pairs below this are never merged, even with low diffusion distance.',
    merge_diffusion_t: 'Diffusion time parameter. Higher values (3-4) consider longer-range connectivity; lower (1-2) focuses on local structure.',
    merge_diffusion_eig_floor: 'Eigenvalue noise floor for diffusion. Eigenvectors below this threshold are discarded as noise.',
}

const defaultSettings: SegmentationSettings = {
  device: 'cuda',
  auto_k: true,
  auto_max_objects: 30,
  min_objects: 3,
  max_objects: 15,
  patch_size: 14,
  absorb_isolated_islands: true,
  min_island_ratio: 0.005,
  use_dino: true,
  dino_model: 'dinov2_vitb14_reg',
  dino_max_dim: 1920,
  wormhole_threshold: 0.65,
  pde_max_dim: 1024,
  pde_rgb_weight: 40.0,
  pde_color_weight: 20.0,
  pde_sem_floor: 0.01,
  pde_wall_weight: 5.0,
  pde_edge_spike_threshold: 1.2,
  use_guided_filtering: true,
  gf_radius: 15,
  gf_eps: 1e-4,
  merge_threshold: 0.90,
  eigengap_stability_threshold: 0.45,
  refine_boundaries: false,
  boundary_smoothness: 3,
  wave_max_iters: 20,
  wave_entry_threshold: 2.0,
  wave_min_core_pixels: 50,
  wave_min_segment_pixels: 100,
  wave_erosion_radius: 8,
  wave_compactness_threshold: 0.08,
  wave_sdf_smooth_radius: 60,
  wave_elastic_alpha: 0.6,
  wave_edge_protection: 8.0,
  eigengap_stability_check: true,
  centroid_collision_threshold: 0.85,
  merge_use_diffusion: true,
  merge_diffusion_threshold: 0.30,
  merge_diffusion_cosine_floor: 0.55,
  merge_diffusion_t: 2,
  merge_diffusion_eig_floor: 0.01,
}

const localSettings = ref<SegmentationSettings>({ ...defaultSettings })

let debounceTimer: ReturnType<typeof setTimeout> | null = null
let isUpdating = false

function parseSettings(json: string | undefined): SegmentationSettings {
  if (!json) return { ...defaultSettings }
  try {
    return { ...defaultSettings, ...JSON.parse(json) }
  } catch {
    return { ...defaultSettings }
  }
}

function loadFromImage() {
  if (!selectedImage.value) {
    localSettings.value = { ...defaultSettings }
    return
  }
  
  const settings = parseSettings(
    selectedImage.value.custom_settings_json || selectedImage.value.effective_settings_json
  )
  isUpdating = true
  localSettings.value = { ...settings }
  setTimeout(() => { isUpdating = false }, 0)
}

onMounted(loadFromImage)

watch(selectedImage, loadFromImage)

function updateSetting(key: keyof SegmentationSettings, value: number | boolean | string) {
  ;(localSettings.value as Record<string, number | boolean | string>)[key] = value
  
  if (key === 'min_objects' && typeof value === 'number' && localSettings.value.max_objects < value) {
    localSettings.value.max_objects = value as number
  }
  
  debouncedSave()
}

function debouncedSave() {
    if (!selectedImage.value) return

    if (debounceTimer) clearTimeout(debounceTimer)
    debounceTimer = setTimeout(async () => {
      if (isUpdating) return
      await store.updateImageSettings(selectedImage.value!.id, { ...localSettings.value })
    }, 500)
  }

async function resetToDefaults() {
    if (!selectedImage.value) return
    await store.clearImageSettings(selectedImage.value.id)
    isUpdating = true
    localSettings.value = { ...defaultSettings }
    setTimeout(() => { isUpdating = false }, 50)
  }

function toggle() {
  collapsed.value = !collapsed.value
  setConfigSectionCollapsed(collapsed.value)
}

function toggleAdvancedCollapse() {
  advancedCollapsed.value = !advancedCollapsed.value
  localStorage.setItem('segprob_advancedSectionCollapsed', String(advancedCollapsed.value))
}
</script>
