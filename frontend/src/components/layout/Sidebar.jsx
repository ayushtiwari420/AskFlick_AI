import { NavLink, useLocation, useNavigate } from 'react-router-dom'
import {
  Activity,
  Bot,
  Cpu,
  Database,
  FileText,
  MessageSquarePlus,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  X,
} from 'lucide-react'
import { useChatSession } from '../../hooks/useChatSession'
import ConversationList from '../chat/ConversationList'
import KnovyraLogo from '../common/KnovyraLogo'

const NAV_SECTIONS = [
  {
    label: 'Knowledge',
    items: [
      { to: '/documents', label: 'Documents', icon: FileText },
      {
        to: '/knowledge-bases',
        label: 'Knowledge Bases',
        icon: Database,
        planned: true,
      },
    ],
  },
  {
    label: 'Platform',
    items: [
      { to: '/models', label: 'Models', icon: Cpu },
      { to: '/system-health', label: 'System Health', icon: Activity },
      { to: '/settings', label: 'Settings', icon: Settings },
    ],
  },
]

export default function Sidebar({
  collapsed = false,
  onToggleCollapse,
  onNavigate,
  showCloseButton = false,
}) {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const {
    conversations,
    activeConversationId,
    conversationsLoading,
    loadingMoreConversations,
    canShowMore,
    canShowLess,
    conversationsError,
    actionError,
    refreshConversations,
    showMoreConversations,
    showLessConversations,
    startNewChat,
    selectConversation,
    renameConversation,
    removeConversation,
  } = useChatSession()

  const handleNewChat = () => {
    startNewChat()
    navigate('/')
    onNavigate?.()
  }

  const handleSelectConversation = async (id) => {
    navigate('/')
    onNavigate?.()
    await selectConversation(id)
  }

  const isNewChatActive = pathname === '/' && !activeConversationId

  return (
    <div className="flex h-full flex-col bg-[var(--color-outer)] text-[var(--color-ink)] select-none">
      {/* Upper-left brand header */}
      <div
        className={`flex h-12 shrink-0 items-center ${
          collapsed ? 'justify-center px-2' : 'justify-between px-3.5'
        }`}
      >
        <div
          title={
            collapsed
              ? 'AskFlick — Intelligence grounded in knowledge'
              : undefined
          }
          className="flex items-center gap-2.5 overflow-hidden"
        >
          <KnovyraLogo size="sm" />
          {!collapsed && (
            <span className="truncate text-[15px] font-semibold tracking-tight text-[var(--color-ink)]">
              AskFlick
            </span>
          )}
        </div>

        {showCloseButton ? (
          <button
            type="button"
            onClick={onNavigate}
            aria-label="Close navigation menu"
            autoFocus
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        ) : (
          !collapsed &&
          onToggleCollapse && (
            <button
              type="button"
              onClick={onToggleCollapse}
              title="Collapse sidebar"
              aria-label="Collapse sidebar"
              className="hidden h-7 w-7 items-center justify-center rounded-lg text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] md:inline-flex"
            >
              <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
            </button>
          )
        )}
      </div>

      {/* Expand button when collapsed */}
      {collapsed && onToggleCollapse && (
        <div className="flex shrink-0 justify-center py-1.5">
          <button
            type="button"
            onClick={onToggleCollapse}
            title="Expand sidebar"
            aria-label="Expand sidebar"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* Navigation */}
      <nav
        aria-label="Primary"
        className="flex min-h-0 flex-1 flex-col px-2.5 py-2"
      >
        <div className="shrink-0 space-y-5">
          {/* Primary workspace actions */}
          <ul className="space-y-1">
            <li>
              <button
                type="button"
                onClick={handleNewChat}
                title={collapsed ? 'New Chat' : undefined}
                className={[
                  'group relative flex h-9 w-full items-center rounded-lg text-[13px] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]',
                  collapsed ? 'justify-center px-2' : 'gap-2.5 px-2.5',
                  isNewChatActive
                    ? 'bg-[var(--color-accent-soft)] font-medium text-[var(--color-ink)]'
                    : 'font-normal text-[#C2C9E2] hover:bg-[var(--color-elevated)]/70 hover:text-[var(--color-ink)]',
                ].join(' ')}
              >
                {isNewChatActive && !collapsed && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-y-2 left-0 w-0.5 rounded-r bg-[var(--color-accent-secondary)]"
                  />
                )}
                <MessageSquarePlus
                  className={`h-4 w-4 shrink-0 ${
                    isNewChatActive
                      ? 'text-[var(--color-accent-secondary)]'
                      : 'text-[var(--color-muted)] group-hover:text-[var(--color-ink)]'
                  }`}
                  aria-hidden="true"
                />
                {!collapsed && <span className="truncate">New Chat</span>}
              </button>
            </li>

            <li>
              <NavLink
                to="/agents"
                onClick={onNavigate}
                title={collapsed ? 'Agents' : undefined}
                className={({ isActive }) =>
                  [
                    'group relative flex h-9 items-center rounded-lg text-[13px] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]',
                    collapsed ? 'justify-center px-2' : 'gap-2.5 px-2.5',
                    isActive
                      ? 'bg-[var(--color-accent-soft)] font-medium text-[var(--color-ink)]'
                      : 'font-normal text-[#C2C9E2] hover:bg-[var(--color-elevated)]/70 hover:text-[var(--color-ink)]',
                  ].join(' ')
                }
              >
                {({ isActive }) => (
                  <>
                    {isActive && !collapsed && (
                      <span
                        aria-hidden="true"
                        className="absolute inset-y-2 left-0 w-0.5 rounded-r bg-[var(--color-accent-secondary)]"
                      />
                    )}
                    <Bot
                      className={`h-4 w-4 shrink-0 ${
                        isActive
                          ? 'text-[var(--color-accent-secondary)]'
                          : 'text-[var(--color-muted)] group-hover:text-[var(--color-ink)]'
                      }`}
                      aria-hidden="true"
                    />
                    {!collapsed && <span className="truncate">Agents</span>}
                  </>
                )}
              </NavLink>
            </li>
          </ul>

          {/* Knowledge & Platform sections */}
          {NAV_SECTIONS.map((group) => (
            <div key={group.label}>
              {!collapsed && (
                <p className="mb-1.5 px-2.5 text-[11px] font-semibold tracking-wider text-[var(--color-muted)]/85 uppercase">
                  {group.label}
                </p>
              )}
              <ul className="space-y-1">
                {group.items.map(({ to, label, icon: Icon, planned }) => (
                  <li key={to}>
                    <NavLink
                      to={to}
                      onClick={onNavigate}
                      title={collapsed ? label : undefined}
                      className={({ isActive }) =>
                        [
                          'group relative flex h-9 items-center rounded-lg text-[13px] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]',
                          collapsed
                            ? 'justify-center px-2'
                            : 'justify-between gap-2 px-2.5',
                          isActive
                            ? 'bg-[var(--color-accent-soft)] font-medium text-[var(--color-ink)]'
                            : 'font-normal text-[#C2C9E2] hover:bg-[var(--color-elevated)]/70 hover:text-[var(--color-ink)]',
                        ].join(' ')
                      }
                    >
                      {({ isActive }) => (
                        <>
                          {isActive && !collapsed && (
                            <span
                              aria-hidden="true"
                              className="absolute inset-y-2 left-0 w-0.5 rounded-r bg-[var(--color-accent-secondary)]"
                            />
                          )}
                          <span className="flex min-w-0 items-center gap-2.5">
                            <Icon
                              className={`h-4 w-4 shrink-0 ${
                                isActive
                                  ? 'text-[var(--color-accent-secondary)]'
                                  : 'text-[var(--color-muted)] group-hover:text-[var(--color-ink)]'
                              }`}
                              aria-hidden="true"
                            />
                            {!collapsed && (
                              <span className="truncate">{label}</span>
                            )}
                          </span>
                          {!collapsed && planned && (
                            <span className="shrink-0 text-[11px] font-medium text-[var(--color-muted)]">
                              Planned
                            </span>
                          )}
                        </>
                      )}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>

        {/* Recent Conversations (independently scrollable) */}
        {!collapsed && (
          <div className="mt-5 flex min-h-0 flex-1 flex-col pt-2">
            <p className="shrink-0 px-2.5 text-[11px] font-semibold tracking-wider text-[var(--color-muted)]/85 uppercase">
              Recent Conversations
            </p>
            <div className="mt-1.5 min-h-0 flex-1 overflow-y-auto">
              <ConversationList
                conversations={conversations}
                activeId={activeConversationId}
                loading={conversationsLoading}
                loadingMore={loadingMoreConversations}
                canShowMore={canShowMore}
                canShowLess={canShowLess}
                error={conversationsError}
                actionError={actionError}
                onRetry={refreshConversations}
                onSelect={handleSelectConversation}
                onRename={renameConversation}
                onDelete={removeConversation}
                onShowMore={showMoreConversations}
                onShowLess={showLessConversations}
              />
            </div>
          </div>
        )}
      </nav>

      {/* Bottom user/session card */}
      <div
        className={`shrink-0 p-2.5 ${
          collapsed ? 'flex justify-center' : ''
        }`}
      >
        <div
          title={collapsed ? 'Workspace User · Local session' : undefined}
          className={`flex items-center rounded-lg ${
            collapsed ? 'justify-center p-1' : 'gap-2.5 px-2.5 py-1.5'
          }`}
        >
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-elevated)] text-xs font-semibold text-[var(--color-accent-secondary)]">
            U
          </div>
          {!collapsed && (
            <div className="min-w-0 leading-tight">
              <p className="truncate text-xs font-medium text-[var(--color-ink)]">
                Workspace User
              </p>
              <p className="truncate text-[11px] text-[var(--color-muted)]">
                Local session
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
