import { Outlet, useLocation } from 'react-router-dom'
import AppShell from '../components/layout/AppShell'
import { useChatSession } from '../hooks/useChatSession'

const ROUTE_META = {
  '/': { section: 'Chat', title: 'New Chat', fullHeight: true },
  '/agents': { section: 'Agents', title: 'My Agents' },
  '/agents/create': { section: 'Agents', title: 'Create Agent' },
  '/agents/new': { section: 'Agents', title: 'Create Agent' },
  '/documents': { section: 'Knowledge', title: 'Documents' },
  '/knowledge-bases': { section: 'Knowledge', title: 'Knowledge Bases' },
  '/models': { section: 'Platform', title: 'Models' },
  '/system-health': { section: 'Platform', title: 'System Health' },
  '/settings': { section: 'Platform', title: 'Settings' },
}

export default function MainLayout() {
  const { pathname } = useLocation()
  const { activeConversation, startNewChat } = useChatSession()

  let meta = ROUTE_META[pathname]
  if (!meta && pathname.startsWith('/agents/') && pathname.endsWith('/edit')) {
    meta = { section: 'Agents', title: 'Edit Agent' }
  }
  meta = meta ?? ROUTE_META['/']
  const isChatRoute = pathname === '/'
  const pageTitle = isChatRoute
    ? activeConversation?.title || 'New Chat'
    : meta.title

  return (
    <AppShell
      section={meta.section}
      pageTitle={pageTitle}
      fullHeight={Boolean(meta.fullHeight)}
      showNewChatAction={isChatRoute && Boolean(activeConversation)}
      onNewChat={startNewChat}
    >
      <Outlet />
    </AppShell>
  )
}
