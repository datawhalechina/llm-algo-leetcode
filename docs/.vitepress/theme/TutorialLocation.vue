<script setup lang="ts">
import { useData, withBase } from 'vitepress'
import type { DefaultTheme } from 'vitepress/theme'
import { computed, ref, watch } from 'vue'
import { tutorialLocation } from './tutorial-location'

defineProps<{ screenMenu?: boolean }>()

const { page, theme } = useData<DefaultTheme.Config>()
const location = computed(() => {
  const sidebar = theme.value.sidebar
  if (sidebar && !Array.isArray(sidebar)) return tutorialLocation(page.value.relativePath, sidebar)
})
const disclosure = ref<HTMLDetailsElement>()

function close(restoreFocus = false) {
  const details = disclosure.value
  if (!details?.open) return
  details.open = false
  if (restoreFocus) details.querySelector('summary')?.focus()
}

function closeOnBlur(event: FocusEvent) {
  if (!disclosure.value?.contains(event.relatedTarget as Node | null)) close()
}

watch(() => page.value.relativePath, () => close())
</script>

<template>
  <details
    v-if="location"
    ref="disclosure"
    class="tutorial-location"
    :class="{ 'screen-menu': screenMenu }"
    @focusout="closeOnBlur"
    @keydown.esc.stop="close(true)"
  >
    <summary :title="'当前位置：' + location.label">
      <span class="visually-hidden">当前位置：</span>
      <span class="location-label">{{ location.label }}</span>
      <span class="vpi-chevron-down" aria-hidden="true" />
    </summary>
    <div class="location-panel">
      <p class="location-heading">当前位置</p>
      <ol>
        <li v-for="ancestor in location.ancestors" :key="ancestor.href">
          <a :href="withBase(ancestor.href)" @click="close()">{{ ancestor.label }}</a>
        </li>
        <li class="current-page" aria-current="page">{{ page.title }}</li>
      </ol>
    </div>
  </details>
</template>

<style scoped>
.tutorial-location {
  position: relative;
  min-width: 0;
  margin-inline-start: 4px;
  padding-inline-start: 12px;
  border-inline-start: 1px solid var(--vp-c-divider);
}

summary {
  display: flex;
  gap: 4px;
  align-items: center;
  min-height: 36px;
  padding-inline: 8px;
  border-radius: 6px;
  color: var(--vp-c-text-2);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  list-style: none;
}

summary::-webkit-details-marker { display: none; }
summary:is(:hover, :focus-visible),
.tutorial-location[open] summary {
  color: var(--tutorial-nav-accent);
  background: var(--tutorial-sidebar-active);
}

.location-label {
  max-width: clamp(105px, 18vw, 240px);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.vpi-chevron-down { flex: none; }
.tutorial-location[open] .vpi-chevron-down { transform: rotate(-90deg); }

.location-panel {
  position: absolute;
  z-index: 1;
  inset-block-start: calc(100% + 8px);
  inset-inline-start: 12px;
  width: min(304px, calc(100vw - 32px));
  padding: 10px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-elv);
  box-shadow: var(--vp-shadow-3);
  white-space: normal;
}

.location-heading {
  padding: 2px 8px 6px;
  color: var(--vp-c-text-2);
  font-size: 12px;
}

.location-panel ol {
  margin-inline-start: 8px;
  padding-inline-start: 8px;
  border-inline-start: 1px solid var(--vp-c-divider);
  list-style: none;
  font-size: 14px;
}

.location-panel a,
.current-page {
  display: block;
  padding: 5px 8px;
  border-radius: 5px;
  overflow-wrap: anywhere;
}

.location-panel a { color: var(--tutorial-nav-accent); }
.location-panel a:hover { background: var(--tutorial-sidebar-active); }
.current-page { color: var(--vp-c-text-1); font-weight: 650; }

@media (768px <= width < 960px) {
  .tutorial-location:not(.screen-menu) .location-panel {
    inset-inline-start: auto;
    inset-inline-end: 0;
  }
}

.screen-menu {
  margin: 8px 0 0;
  padding: 0 0 8px;
  border: 0;
  border-bottom: 1px solid var(--vp-c-divider);
}

.screen-menu summary { justify-content: space-between; }
.screen-menu .location-label { max-width: 100%; }
.screen-menu .location-panel {
  position: static;
  width: auto;
  margin-top: 6px;
  box-shadow: none;
}
</style>
