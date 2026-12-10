<script setup lang="ts">
import { useData, useRoute, withBase } from 'vitepress'
import { computed, onMounted, ref } from 'vue'
import { getTaskReturn } from '../topic-task-data'

defineProps<{ atEnd?: boolean }>()

const route = useRoute()
const { page } = useData()
const mounted = ref(false)
onMounted(() => { mounted.value = true })
const task = computed(() => mounted.value ? getTaskReturn(route.query, page.value.relativePath) : undefined)
</script>

<template>
  <a
    v-if="task"
    class="task-return-link"
    :class="{ 'task-return-at-end': atEnd }"
    :href="withBase(task.href)"
    :title="`返回${task.topicTitle} · Task ${task.number}`"
    :aria-label="`返回${task.topicTitle} · Task ${task.number}`"
  >
    <span aria-hidden="true">←</span> 返回{{ atEnd ? task.topicTitle + ' ·' : '' }} Task {{ task.number }}
  </a>
</template>

<style scoped>
.task-return-link {
  display: inline-flex;
  flex: none;
  align-items: center;
  gap: 4px;
  min-height: 36px;
  margin-inline-start: 8px;
  padding-inline: 8px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  color: var(--tutorial-nav-accent);
  font-size: 13px;
  font-weight: 650;
  white-space: nowrap;
}

.task-return-at-end {
  margin: 22px 0 14px;
}

.task-return-link:is(:hover, :focus-visible) {
  background: var(--tutorial-sidebar-active);
}
</style>
